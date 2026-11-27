"""Shared RUL training lifecycle and model state."""
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from rulforge.architectures.compositions import EncodedRegressor
from rulforge.data import SensorPartitions
from rulforge.evaluation import evaluate_predictions
from rulforge.trainers.prediction import prediction_inputs
from rulforge.trainers._state import BestCheckpoint, select_device
from .strategies.sampling import LoaderPartitions

LOGGER = logging.getLogger(__name__)


@dataclass
class Stage:
    """Describe one optimization stage in a trainer's execution plan.

    Parameters
    ----------
    name : str
        Registered component name.
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    train : object
        Training split or batches for the operation.
    epochs : int
        Positive maximum number of epochs for this training stage.
    objective : object
        Objective callable used by the training step or loss calculation.
    optimization : object
        Policy creating the stage optimizer and applying updates.
    parameters : object
        Model parameters participating in optimization or regularization.
    validate : object
        Computes the stage validation score used for scheduling and
        checkpointing. Default is ``None``.
    patience : int
        Number of validation epochs used by the early-stopping policy. Default
        is ``None``.
    warmup : int
        Number of initial epochs before the warmup rule permits checkpointing.
        Default is ``0``.
    schedule_before_stop : bool
        Advance the scheduler before evaluating early stopping. Default is
        ``False``.
    start_epoch : object
        Hook called with the one-based epoch before entering its batches.
        Default is ``None``.
    validation_mode : object
        Optional hook setting model mode immediately before validation. Default
        is ``None``.
    checkpoint_model : object
        Module whose weights are checkpointed. None uses the stage model.
        Default is ``None``.
    initial_score : float
        Initial comparison value for the best checkpoint. Default is
        ``float('inf')``.
    stopping_policy : object
        Optional validation stopping rule used instead of the default patience
        check. Default is ``None``.
    restore_best : bool
        Restore the best saved checkpoint at the end of this stage. Default is
        ``True``.
    clip_parameters : object
        Supplies parameters for gradient clipping. None uses the stage model
        parameters. Default is ``None``.
    release_to_cpu : bool
        Release the stage model from the accelerator after fitting.
    """
    name: str
    model: torch.nn.Module
    train: object
    epochs: int
    objective: object
    optimization: object
    parameters: object
    validate: object = None
    patience: int = None
    warmup: int = 0
    schedule_before_stop: bool = False
    start_epoch: object = None
    validation_mode: object = None
    checkpoint_model: object = None
    initial_score: float = float("inf")
    stopping_policy: object = None
    restore_best: bool = True
    clip_parameters: object = None
    release_to_cpu: bool = False


class BaseTrainer:
    """Execute a staged RUL experiment and manage its checkpoints.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture.
    regression_loss : callable
        Downstream regression objective.
    fine_tuning_strategy : callable
        Selects the parameters optimized during fine-tuning.
    hyperparameters : mapping
        Resolved configuration for the stage plan, optimization and evaluation.
    data : rulforge.data.SensorPartitions or rulforge.trainers.LoaderPartitions
        Trajectory data or method-ready loaders.
    pretraining_loss : callable or None
        Objective used for the representation learning stage. Default is
        ``None``.
    sampling_strategy : callable or None
        Converts trajectory data to loader partitions. Required for sensor
        partitions. Default is ``None``.
    optimization_strategy : object or None
        Creates optimizers and controls their update policy. Default is
        ``None``.
    model : torch.nn.Module or None
        Explicit model. None composes the supplied encoder and regressor.
        Default is ``None``.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU. Default is ``None``.
    random_seed : int or None
        Seed for Python, NumPy and Torch random number generators. Default is
        ``None``.
    model_name : str or None
        Method name used for dispatch or report metadata, as applicable.
        Default is ``None``.
    dataset_name : str or None
        Dataset identifier used to choose a configured reader. Default is
        ``None``.
    prediction_adapter : callable or None
        Callable receiving the model, selected loader and all loader
        partitions. Default is ``None``.
    validation_loss : callable or None
        Objective used when selecting checkpoints. Default is ``None``.
    auxiliary_losses : mapping or None
        Named supplemental objectives. Default is ``None``.
    pretraining_components : torch.nn.Module or sequence or None
        Preparation modules included in the experiment checkpoint. Default is
        ``None``.
    pretraining_parameter_selection : callable or None
        Selects pretraining parameters. None uses the fine-tuning strategy.
        Default is ``None``.
    stages : callable or None
        Stage factory returning the preparation and downstream stage sequences.
        Default is ``None``.

    Notes
    -----
    Use :func:`rulforge.experiment` for a complete preset. A custom trainer
    receives the model components and a stage plan that determines the
    objectives, optimizers and validation policy.

    Attributes
    ----------
    model : torch.nn.Module
        Model trained by the execution plan.
    history : list of dict
        Stage and epoch summaries.
    """
    def __init__(self, encoder, regressor, regression_loss, fine_tuning_strategy,
                 hyperparameters, data, pretraining_loss=None, sampling_strategy=None,
                 optimization_strategy=None, model=None, device=None, random_seed=None,
                 model_name=None, dataset_name=None, prediction_adapter=None,
                 validation_loss=None, auxiliary_losses=None, pretraining_components=None,
                 pretraining_parameter_selection=None, stages=None, model_device=None):
        """See the class documentation for initialization parameters."""
        if model is None:
            if not isinstance(encoder, torch.nn.Module) or not isinstance(regressor, torch.nn.Module):
                raise TypeError("Supply a model or a torch encoder and regressor")
            model = EncodedRegressor(encoder, regressor)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("The fitted model must be a torch module")
        if not callable(regression_loss) or not callable(fine_tuning_strategy):
            raise TypeError("Regression objective and fine-tuning strategy must be callable")
        if not isinstance(data, LoaderPartitions) and not callable(sampling_strategy):
            raise TypeError("Preprocessed trajectories require a sampling strategy")
        self.device = select_device(device)
        self.model_device = torch.device(model_device) if model_device is not None else self.device
        self.model = model.to(self.model_device)
        self.encoder = encoder
        self.regressor = regressor
        self.pretraining_components = pretraining_components
        self.pretraining_parameter_selection = pretraining_parameter_selection or fine_tuning_strategy
        self.pretraining_loss = self._prepare_loss(pretraining_loss)
        self.validation_loss = self._prepare_loss(validation_loss)
        self.auxiliary_losses = {name: self._prepare_loss(loss) for name, loss in (auxiliary_losses or {}).items()}
        self.regression_loss = self._prepare_loss(regression_loss)
        self.fine_tuning_strategy = fine_tuning_strategy
        self.optimization_strategy = optimization_strategy
        self.hyperparameters = hyperparameters
        self.data = data
        self.sampling_strategy = sampling_strategy
        self.random_seed = random_seed
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.prediction_adapter = prediction_adapter
        self._preset_prediction = None
        self.stage_plan = stages
        self.history = []
        self._stage_state = {}
        self._seeded = False
        self.loaders = None

    def _prepare_loss(self, loss):
        return loss.to(self.device) if isinstance(loss, torch.nn.Module) else loss

    @staticmethod
    def seed(value):
        """Seed Python, NumPy and Torch random number generators.

        Parameters
        ----------
        value : int or None
            Seed applied to Python, NumPy and Torch. None leaves random state
            unchanged.
        """
        if value is not None:
            random.seed(value)
            np.random.seed(value)
            torch.manual_seed(value)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(value)

    def _build_dataloaders(self):
        if self.loaders is None:
            self.loaders = self.data if isinstance(self.data, LoaderPartitions) else self.sampling_strategy(self.data)
        return self.loaders

    def _stages(self):
        if self.stage_plan is None:
            raise TypeError("Supply a training stage plan")
        return self.stage_plan(self)

    def _run(self, stages):
        if not self._seeded:
            self.seed(self.random_seed)
            self._seeded = True
        for stage in stages:
            try:
                self._fit_stage(stage)
            finally:
                if stage.release_to_cpu:
                    stage.model.cpu()
        return self.model

    def fit(self):
        """Run all preset stages and return the fitted torch module.

        Returns
        -------
        torch.nn.Module
            Fitted experiment model.

        Notes
        -----
        Fitting constructs method-specific loaders on first use and runs the
        preparation and downstream stages in order. Use pretrain or fine_tune when
        only one part of the preset is required.
        """
        self._build_dataloaders()
        preparation, downstream = self._stages()
        self._run(preparation)
        return self._run(downstream)

    def pretrain(self):
        """Run the preparation stages of the training plan.

        Returns
        -------
        torch.nn.Module
            Experiment model after its preparation stages.
        """
        self._build_dataloaders()
        return self._run(self._stages()[0])

    def fine_tune(self):
        """Run the downstream stages of the training plan.

        Returns
        -------
        torch.nn.Module
            Experiment model after downstream fitting.
        """
        self._build_dataloaders()
        return self._run(self._stages()[1])

    def _to_device(self, batch):
        if torch.is_tensor(batch):
            return batch.to(self.device)
        if isinstance(batch, (tuple, list)):
            return tuple(self._to_device(value) for value in batch)
        if isinstance(batch, dict):
            return {key: self._to_device(value) for key, value in batch.items()}
        return batch

    def _training_step(self, stage, batch, optimizer):
        clip_parameters = stage.clip_parameters if stage.clip_parameters is not None else stage.model.parameters
        objective = lambda: stage.objective(stage.model, self._to_device(batch))
        return stage.optimization.update(optimizer, objective, clip_parameters())

    def _fit_stage(self, stage):
        """Apply the stage's update, validation and checkpoint policies.

        Parameters
        ----------
        stage : Stage
            Batch objective, optimization policy, validation policy and
            execution limits for this training stage.

        Notes
        -----
        Parameter selection occurs before the optimizer is built. The epoch
        hook can change trainability after that selection. Checkpoint
        eligibility, scheduler timing and stopping follow the stage settings.
        """
        if stage.epochs < 1:
            raise ValueError("At least one epoch is required for " + stage.name)
        stage.model.to(self.device)
        parameters = list(stage.parameters(stage.model))
        if not parameters:
            raise ValueError("No trainable parameters for " + stage.name)
        optimizer, scheduler = stage.optimization.configure(parameters)
        checkpoint = BestCheckpoint(stage.patience if stage.patience is not None else float("inf"))
        checkpoint.score = stage.initial_score
        checkpoint_model = stage.checkpoint_model if stage.checkpoint_model is not None else stage.model
        for epoch in range(1, stage.epochs + 1):
            stage.model.train()
            if stage.start_epoch is not None:
                stage.start_epoch(epoch)
            steps, total = 0, 0.
            for batch in stage.train:
                if getattr(stage.optimization, "skip_singletons", False) and len(batch[0]) == 1:
                    continue
                total += self._training_step(stage, batch, optimizer)
                steps += 1
            if not steps:
                raise ValueError("No usable batches for " + stage.name)
            score = None
            if stage.validate is not None:
                if stage.validation_mode is None:
                    stage.model.eval()
                else:
                    stage.validation_mode(stage.model)
                with torch.no_grad():
                    score = float(stage.validate(stage.model))
                if not math.isfinite(score):
                    raise FloatingPointError("Nonfinite validation objective for " + stage.name)
                if epoch > stage.warmup or stage.epochs <= stage.warmup:
                    checkpoint.observe(checkpoint_model, score)
            mean_loss = total / steps
            self.history.append(dict(stage=stage.name, epoch=epoch, training_loss=mean_loss, validation=score))
            LOGGER.info("%s epoch %d: training %.6f, validation %s", stage.name, epoch, mean_loss, score)
            if scheduler is not None and (stage.schedule_before_stop or not checkpoint.should_stop):
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(score)
                else:
                    scheduler.step()
            if checkpoint.should_stop or (stage.stopping_policy and stage.stopping_policy(score)):
                break
        if stage.restore_best:
            checkpoint.restore(checkpoint_model)

    def predict(self, loader=None, validation=False):
        """Collect predictions, matching targets and any representations or
        distributions.

        Parameters
        ----------
        loader : iterable or None
            Batches matching the model's sampling contract. Default is ``None``.
        validation : bool
            Use validation data in place of test data when selecting a default
            loader. Default is ``False``.

        Returns
        -------
        dict
            Original-unit targets of shape (observations,), with y_pred or a native
            distribution and optional latent features. Multi-task experiments
            supply named binary targets and probabilities under ``auxiliary``.

        Notes
        -----
        Prediction formats are described by
        :meth:`rulforge.evaluation.evaluator.Evaluator.evaluate`. The scored
        observation axis can represent eligible windows or one terminal
        observation per trajectory, depending on the preset and split.

        See Also
        --------
        rulforge.evaluation.evaluator.Evaluator.evaluate
        """
        loaders = self._build_dataloaders()
        if loader is None:
            loader = loaders.validation if validation else loaders.test
            if validation and loaders.prediction_validation is not None:
                loader = loaders.prediction_validation
        if self.prediction_adapter is not None:
            return self.prediction_adapter(self.model, loader, loaders)
        if self._preset_prediction is not None:
            return self._preset_prediction(self.model, loader, loaders.train, loaders.scale, self.device, validation)
        return prediction_inputs(self.model_name, loader, self.model, loaders.train,
                                 loaders.scale, self.device, validation)

    def encode(self, loader=None, validation=False):
        """Collect the latent representation on the selected split.

        Parameters
        ----------
        loader : iterable or None
            Batches matching the model's sampling contract. Default is ``None``.
        validation : bool
            Use validation data in place of test data when selecting a default
            loader. Default is ``False``.

        Returns
        -------
        numpy.ndarray or None
            Latent features of shape (observations, latent_features), if available.
        """
        return self.predict(loader, validation).get("representations")

    def evaluate(self, loader=None, validation=False, prediction=None, **options):
        """Evaluate predictions and optionally write a strict JSON report.

        Parameters
        ----------
        loader : iterable or None
            Batches matching the model's sampling contract. Default is ``None``.
        validation : bool
            Use validation data in place of test data when selecting a default
            loader. Default is ``False``.
        prediction : mapping or None
            Result of predict() if already computed. None requests prediction.
            Default is ``None``.
        **options : dict
            Keyword options forwarded to the evaluator, including metrics and
            output_path.

        Returns
        -------
        dict
            JSON-ready metrics grouped by family, with a value, status and reason
            per metric.
        """
        settings = self.hyperparameters.get("evaluation", {})
        options.setdefault("metrics", settings.get("metrics"))
        options.setdefault("evaluation_parameters", settings.get("parameters"))
        options.setdefault("dataset", self.dataset_name)
        options.setdefault("model_name", self.model_name)
        options.setdefault("partition", "validation" if validation else "test")
        options.setdefault("random_seed", self.random_seed)
        options.setdefault("config", getattr(self.model, "rul_config", self.hyperparameters))
        if prediction is None:
            prediction = self.predict(loader, validation)
        if loader is None and self.prediction_adapter is None and isinstance(self.data, SensorPartitions):
            for key, value in self.data.evaluation_metadata(prediction["y_true"], validation).items():
                options.setdefault(key, value)
        return evaluate_predictions(**prediction, **options)

    def save_checkpoint(self, path):
        """Save weights, trainability and stage history to a local checkpoint.

        Parameters
        ----------
        path : str or path-like
            Filesystem path for the operation.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=str(path.parent), delete=False) as stream:
            temporary = stream.name
        try:
            modules = self._checkpoint_modules()
            states = {name: module.state_dict() for name, module in modules.items()}
            gradients = {name: {key: p.requires_grad for key, p in module.named_parameters()}
                         for name, module in modules.items()}
            torch.save(dict(modules=states, trainable=gradients, history=self.history,
                            stage_state=self._stage_state,
                            experiment=getattr(self, "experiment_settings", None)), temporary)
            os.replace(temporary, str(path))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load_checkpoint(self, path):
        """Restore a trusted checkpoint into the existing trainer.

        Parameters
        ----------
        path : str or path-like
            Filesystem path for the operation.

        Returns
        -------
        rulforge.trainers.BaseTrainer
            Trainer with restored weights, trainability and stage history.

        Notes
        -----
        The current architecture and pretraining components must match the
        checkpoint. The checkpoint contains model and stage state. Optimizers are
        created when fitting begins.
        """
        return self._restore_checkpoint(torch.load(str(path), map_location=self.model_device))

    def _restore_checkpoint(self, checkpoint):
        for name, module in self._checkpoint_modules().items():
            module.load_state_dict(checkpoint["modules"][name])
            flags = checkpoint["trainable"][name]
            parameters = dict(module.named_parameters())
            for key, parameter in parameters.items():
                parameter.requires_grad_(flags[key])
        self.history = checkpoint["history"]
        self._stage_state = checkpoint.get("stage_state", {})
        return self

    def _checkpoint_modules(self):
        modules = {"model": self.model}
        components = self.pretraining_components
        if isinstance(components, torch.nn.Module):
            modules["pretraining"] = components
        elif isinstance(components, (tuple, list)):
            modules.update(("component_" + str(i), module) for i, module in enumerate(components)
                           if isinstance(module, torch.nn.Module))
        if isinstance(self.pretraining_loss, torch.nn.Module):
            modules["pretraining_loss"] = self.pretraining_loss
        custom = (getattr(self, "experiment_settings", None) or {}).get("custom", ())
        if "loss" in custom and isinstance(self.regression_loss, torch.nn.Module):
            modules["regression_loss"] = self.regression_loss
        return modules

"""Shared RUL training lifecycle and model state."""

from dataclasses import replace

import torch
from ..data import SensorPartitions
from ..evaluation import evaluate_predictions
from rulforge.methods._prediction import label_scale, point_forecast
from ..core.device import move_batch, select_device
from rulforge.core.training.checkpoint import load_trusted_checkpoint, restore_modules, save_checkpoint
from rulforge.core.training.epochs import fit_stages
from rulforge.core.training.seed import seed_training
from rulforge.core.training.update import stage_update
from ..data.sampling.loader_partitions import LoaderPartitions


class BaseTrainer:
    """Bind a method's model, loaders, losses and recipes for an experiment."""

    def __init__(self, *, model, regression_loss, fine_tuning_strategy, hyperparameters, data,
                 pretraining_loss=None, sampling_strategy=None, optimization_strategy=None,
                 device=None, random_seed=None, model_name=None, dataset_name=None,
                 prediction_adapter=None, validation_loss=None, auxiliary_losses=None,
                 pretraining_components=None, pretraining_parameter_selection=None,
                 stages=None, model_device=None, forecast=None):
        if not isinstance(model, torch.nn.Module):
            raise TypeError("The fitted model must be a torch module")
        if not callable(regression_loss) or not callable(fine_tuning_strategy):
            raise TypeError("Regression objective and fine-tuning strategy must be callable")
        if not isinstance(data, LoaderPartitions) and not callable(sampling_strategy):
            raise TypeError("Preprocessed trajectories require a sampling strategy")
        self.device = select_device(device)
        self.model_device = torch.device(model_device) if model_device is not None else self.device
        self.model = model.to(self.model_device)
        self.encoder = getattr(model, "encoder", None)
        self.regressor = getattr(model, "regressor", None)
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
        self.dataset_info = dataset_name
        self.prediction_adapter = prediction_adapter
        self.forecast = forecast
        self.stage_plan = stages
        self.history = []
        self._stage_state = {}
        self._seeded = False
        self._has_validation = True
        self.loaders = None

    def _prepare_loss(self, loss):
        return loss.to(self.device) if isinstance(loss, torch.nn.Module) else loss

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
            seed_training(self.random_seed)
            self._seeded = True
        if not self._has_validation:
            stages = (replace(stage, validate=None, patience=None, stopping_policy=None,
                              restore_best=False) for stage in stages)
        fit_stages(stages, self.device, self.history, self._training_step)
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
        return move_batch(batch, self.device)

    def _training_step(self, stage, batch, optimizer):
        return stage_update(stage, batch, optimizer, self.device)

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
        if self.forecast is not None:
            return self.forecast(self, loader, validation)
        return point_forecast(self.model, loader, label_scale(loaders.scale), self.device)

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
        options.setdefault("dataset", self.dataset_info)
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
        save_checkpoint(path, self._checkpoint_modules(), self.history, self._stage_state,
                        getattr(self, "experiment_settings", None))

    def load_checkpoint(self, path):
        """Restore a trusted checkpoint into the existing trainer.

        Parameters
        ----------
        path : str or path-like
            Filesystem path for the operation.

        Returns
        -------
        rulforge.methods._experiment.BaseTrainer
            Trainer with restored weights, trainability and stage history.

        Notes
        -----
        The current architecture and pretraining components must match the
        checkpoint. The checkpoint contains model and stage state. Optimizers are
        created when fitting begins.
        """
        return self._restore_checkpoint(load_trusted_checkpoint(path, map_location=self.model_device))

    def _restore_checkpoint(self, checkpoint):
        restore_modules(checkpoint, self._checkpoint_modules())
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

"""Shared fit and prediction interface for predefined methods."""

from dataclasses import replace

import numpy as np
from torch import nn

from rulforge.core.training.checkpoint import load_trusted_checkpoint
from rulforge.components.generic.projectors.pipeline import projector_stages
from rulforge.configs.model_configuration import load_config
from rulforge.core.device import select_device
from rulforge.data import SensorPartitions
from rulforge.data._inputs import censoring_masks, sensor_runs, supervised_split
from rulforge.methods._prediction import label_scale, point_forecast
from rulforge.methods._prediction_data import prediction_loader


def _resolve_learning_rate(learning_rate, lr):
    """Resolve the public learning rate and historical spelling."""
    if learning_rate is not None and lr is not None and learning_rate != lr:
        raise ValueError("Supply one learning_rate")
    return lr if learning_rate is None else learning_rate


class _FittableModel:
    """Fit RUL predictors on user-provided sensor histories."""

    _forecast = staticmethod(point_forecast)
    _sequence_targets = False
    _terminal_window_only = True
    _validation_loader_index = None
    _trainer_class = None

    def __init__(self, *, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder=None, projector="original",
                 regressor=None, decoder=None, overrides=None):
        lr = _resolve_learning_rate(learning_rate, lr)
        options = dict(overrides or {}, **self._supplied(dict(epochs=epochs, batch_size=batch_size, lr=lr)))
        self._config = load_config(self._preset, overrides=self._supplied(options))
        self._components = {role: value for role, value in (
            ("encoder", encoder), ("regressor", regressor), ("decoder", decoder),
        ) if value is not None and value != "original"}
        if projector != "original":
            self._components["projector"] = projector
        self._seed = seed
        self._device = select_device(device)
        self._window_size = window_size
        self._feature_extractor = feature_extractor
        self._trainer = None
        self._stage_frozen = ()

    @staticmethod
    def _supplied(options):
        specified = {}
        for name, value in options.items():
            if isinstance(value, dict):
                value = _FittableModel._supplied(value) or None
            if value is not None:
                specified[name] = value
        return specified

    @property
    def network(self):
        """The fitted PyTorch module, or None before fitting."""
        return None if self._trainer is None else self._trainer.model

    @property
    def history(self):
        """Training and validation scores for completed epochs."""
        return [] if self._trainer is None else self._trainer.history

    def fit(self, X, y=None, *, validation_data=None, unlabelled=None,
            censored=None):
        """Fit using aligned windows and remaining-life observations.

        Parameters
        ----------
        X : array-like, sequence of arrays, or SensorPartitions
            A pre-windowed array of shape (windows, time, channels), ordered
            arrays grouped by trajectory, or raw (time, channels) histories
            with a constructor window size. Temporal samplers need trajectory
            boundaries and chronological order. With SensorPartitions, supply
            all split information through that object.
        y : array-like or sequence of arrays, optional
            Aligned observed RUL at window endpoints or at raw sensor rows.
            See the model's input contract for step-wise targets and censoring.
        validation_data : tuple, optional
            Held-out (X, y) pair. Without it, validation scoring, early
            stopping, best-weight selection and validation-driven scheduling
            are disabled.
        unlabelled : array-like or sequence of arrays, optional
            Additional ordered sensor histories for models with an input-only
            training stream.
        censored : sequence of array-like, optional
            Boolean masks, one per training trajectory, aligned to prepared
            windows. True marks censored RUL in models that use these masks.

        Returns
        -------
        estimator
            This estimator with the fitted model and training history.
        """
        from rulforge.methods._assembly import make_trainer

        if isinstance(X, SensorPartitions):
            if any(value is not None for value in (y, validation_data, unlabelled, censored)):
                raise TypeError("Supply split options through SensorPartitions when using that input")
            # Legacy samplers allocate a prediction stream during assembly.
            # Use validation for that stream and leave test data with the caller.
            partitions = replace(X, test=X.validation, test_metadata=None)
        else:
            censored = censoring_masks(censored)
            sequence_targets = self._sequence_targets
            train = supervised_split(X, y, self._window_size, sequence_targets=sequence_targets,
                                     censored=censored)
            if validation_data is not None:
                validation = supervised_split(*validation_data, self._window_size,
                                              sequence_targets=sequence_targets)
            elif censored is not None:
                observed = [(run[~mask], targets[~mask])
                            for run, targets, mask in zip(*train, censored) if not mask.all()]
                if not observed:
                    raise ValueError("Supply observed RUL targets for validation")
                validation = tuple(zip(*observed))
            else:
                validation = train
            partitions = SensorPartitions(
                train, validation, validation,
                validation_labels_known=validation_data is not None or censored is not None,
                pretraining=None if unlabelled is None else sensor_runs(unlabelled, self._window_size),
                training_censored=censored, shared_validation_runs=False)

        shape = tuple(partitions.train[0][0].shape[1:])
        if partitions.pretraining is not None and not len(partitions.pretraining):
            raise ValueError("Supply at least one unlabelled trajectory or omit unlabelled")
        streams = [partitions.validation[0], partitions.test[0]]
        if partitions.pretraining is not None:
            streams.append(partitions.pretraining)
        if any(run.shape[1:] != shape for stream in streams for run in stream):
            raise ValueError("Window length and channel count must match across all splits")
        config = self._runtime_config(fit_raw=not isinstance(X, SensorPartitions))
        extractor = self._feature_extractor
        previously_frozen = set(self._stage_frozen)
        for parameter in previously_frozen:
            parameter.requires_grad_(True)
        trainable = {parameter for selection in self._components.values()
                     for module in projector_stages(selection) if isinstance(module, nn.Module)
                     for parameter in module.parameters() if parameter.requires_grad}
        try:
            trainer = make_trainer(self._preset, config, partitions, self._device, extractor, self._seed,
                                   initialize_network=self._initialize_network, stages=self._stages,
                                   trainer_class=self._trainer_class, forecast=self._forecast_split)
            trainer._has_validation = isinstance(X, SensorPartitions) or validation_data is not None
            trainer.fit()
        except Exception:
            for parameter in trainable:
                parameter.requires_grad_(parameter not in previously_frozen)
            raise
        self._stage_frozen = tuple(parameter for parameter in trainable if not parameter.requires_grad)
        self._trainer = trainer
        self._shape = shape
        return self

    def _runtime_config(self, *, fit_raw=False):
        config = dict(self._config)
        if self._components:
            config["architectures"] = dict(config["architectures"], **self._components)
        if fit_raw and config["training"]["sampling"] in ("lstm", "graph"):
            config["preprocessing"] = dict(config.get("preprocessing", {}), complete_only=False)
        if config["training"]["sampling"] == "graph" and self._seed is not None:
            config["graph_seed"] = self._seed
        if "ensemble" in config and self._seed is not None:
            config["ensemble"] = dict(config["ensemble"], seed=self._seed)
        return config

    def predict(self, X, *, terminal=False):
        """Return forecasts in the original RUL units.

        Parameters
        ----------
        X : array-like or sequence of arrays
            Model inputs with the same window and channel geometry as fit.
        terminal : bool, optional
            Select the final window of each trajectory. A trajectory matching
            estimator can still use the earlier windows to form its prediction.

        Returns
        -------
        dict
            Point or distributional outputs, plus representations and
            auxiliary forecasts where the model provides them.
        """
        return self._predict(X, terminal=terminal)

    def _predict(self, X, y=None, *, terminal=False):
        if self._trainer is None:
            raise RuntimeError("Call fit() before predict()")
        if y is None:
            runs = sensor_runs(X, self._window_size)
            targets = [np.zeros(len(run), dtype=np.float32) for run in runs]
        else:
            runs, targets = supervised_split(X, y, self._window_size, terminal_only=True,
                                             sequence_targets=self._sequence_targets)
        if terminal and self._terminal_window_only:
            runs, targets = [run[-1:] for run in runs], [target[-1:] for target in targets]
        if any(run.shape[1:] != self._shape for run in runs):
            raise ValueError("Prediction windows must match the fitted time and channel dimensions")
        result = self._trainer.predict(self._prediction_data(self._trainer, runs, targets))
        if y is None:
            result.pop("y_true", None)
            for event in result.get("auxiliary", {}).values():
                event.pop("y_true", None)
        return result

    def evaluate(self, X, y, *, terminal=False, metrics=None):
        """Score observed RUL against predictions on supplied windows.

        Parameters
        ----------
        X : array-like or sequence of arrays
            Evaluation inputs with fitted window geometry.
        y : array-like or sequence of arrays
            Observed RUL in original dataset units.
        terminal : bool, optional
            Score each trajectory's final window.
        metrics : sequence of str or None, optional
            Metric identifiers. None uses the evaluator defaults.

        Returns
        -------
        dict
            Evaluation report with values and applicability status.
        """
        from rulforge.evaluation import evaluate_predictions

        return evaluate_predictions(**self._predict(X, y, terminal=terminal), metrics=metrics)

    def _prediction_data(self, trainer, runs, targets):
        return prediction_loader(trainer.hyperparameters, runs, targets, label_scale(trainer.loaders.scale))

    def _forecast_split(self, trainer, loader, validation):
        index = self._validation_loader_index
        if index is not None and isinstance(loader, (tuple, list)) and len(loader) == 2:
            loader = loader[index]
        return self._forecast(trainer.model, loader, label_scale(trainer.loaders.scale), trainer.device)

    def save_checkpoint(self, path):
        """Save the fitted network and its training state to a path.

        Parameters
        ----------
        path : str or path-like
            Destination checkpoint. Fit must have completed before saving.

        Returns
        -------
        None
        """
        if self._trainer is None:
            raise RuntimeError("Call fit() before save_checkpoint()")
        trainer = self._trainer
        context = dict(shape=self._shape, scale=trainer.loaders.scale, preset=self._preset)
        if self._preset == "similarity":
            previous = trainer._stage_state.get("prediction", {})
            context["references"] = previous.get("references", trainer.data.train[0])
        if "ensemble" in trainer.hyperparameters:
            context["ensemble_seed"] = trainer.hyperparameters["ensemble"]["seed"]
        trainer._stage_state["prediction"] = context
        trainer.save_checkpoint(path)

    def load_checkpoint(self, path):
        """Load weights and training state into an initialized model.

        Parameters
        ----------
        path : str or path-like
            Trusted checkpoint path. Use the same architecture and components.
            Window regression and similarity checkpoints include input geometry
            for restoring before fit. Older checkpoints need an initialized trainer.

        Returns
        -------
        estimator
            This estimator with the restored training state.
        """
        checkpoint = load_trusted_checkpoint(path, map_location="cpu")
        context = checkpoint.get("stage_state", {}).get("prediction")
        if context is not None and context["preset"] != self._preset:
            raise ValueError("Checkpoint recipe must match the estimator configuration")
        trainer = self._trainer
        if trainer is None:
            if context is None:
                raise RuntimeError("Fit with matching geometry before loading this historical checkpoint")
            trainer = self._restore_trainer(context)
        trainer._restore_checkpoint(checkpoint)
        if context is not None:
            trainer.loaders.scale = context["scale"]
            model = trainer.model
            if "ensemble_seed" in context:
                model.seeds = tuple((context["ensemble_seed"] + i) % (2 ** 32)
                                    for i in range(len(model.members)))
            if "references" in context:
                for field in ("test", "prediction_validation"):
                    split = getattr(trainer.loaders, field, None)
                    if isinstance(split, tuple) and len(split) == 3:
                        setattr(trainer.loaders, field, (context["references"], *split[1:]))
        if self._trainer is None:
            self._shape = tuple(context["shape"])
        self._trainer = trainer
        return self

    def _restore_trainer(self, context):
        from rulforge.methods._assembly import make_trainer

        config = self._runtime_config(fit_raw=True)
        if config["training"]["sampling"] not in ("lstm", "graph", "preprocessing_similarity"):
            raise RuntimeError("Fit with matching data before loading this recipe's checkpoint")
        if "ensemble_seed" in context:
            config["ensemble"] = dict(config["ensemble"], seed=context["ensemble_seed"])
        # Geometry initializes deferred components. Restoration performs no
        # optimizer steps and predictions require fresh input windows.
        references = context.get("references")
        windows = [np.zeros((2, *context["shape"]), dtype=np.float32)] if references is None else references
        targets = [np.arange(len(run) - 1, -1, -1, dtype=np.float32) for run in windows]
        split = windows, targets
        partitions = SensorPartitions(split, split, split, shared_validation_runs=False)
        return make_trainer(self._preset, config, partitions, self._device, self._feature_extractor,
                            self._seed, initialize_network=self._initialize_network, stages=self._stages,
                            trainer_class=self._trainer_class, forecast=self._forecast_split)

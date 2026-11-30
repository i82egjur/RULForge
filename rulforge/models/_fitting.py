"""Shared fit and prediction interface for predefined methods."""

import numpy as np
from torch import nn

from rulforge.architectures.projector.pipeline import projector_stages
from rulforge.configs.model_configuration import load_config
from rulforge.core.device import DevicePolicy
from rulforge.data import SensorPartitions
from rulforge.data._inputs import censoring_masks, sensor_runs, supervised_split


class _FittableModel:
    """Fit RUL predictors on user-provided sensor histories."""

    def __init__(self, *, epochs=None, batch_size=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder=None, projector="original",
                 regressor=None, decoder=None, overrides=None):
        options = dict(overrides or {}, epochs=epochs, batch_size=batch_size, lr=lr)
        self._config = load_config(self._preset, overrides=self._supplied(options))
        self._components = {role: value for role, value in (
            ("encoder", encoder), ("regressor", regressor), ("decoder", decoder),
        ) if value is not None and value != "original"}
        if projector != "original":
            self._components["projector"] = projector
        self._seed = seed
        self._device = DevicePolicy.select_device(device)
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

    def fit(self, X, y=None, *, validation_data=None, test_data=None, unlabelled=None,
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
        validation_data, test_data : tuple, optional
            Held-out (X, y) pairs. If validation is omitted, fit uses training
            observations for the validation score. Supplying test data enables
            prediction without passing X again.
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
        from rulforge.training._assembly import make_trainer

        if isinstance(X, SensorPartitions):
            if any(value is not None for value in (y, validation_data, test_data, unlabelled,
                                                   censored)):
                raise TypeError("Supply split options through SensorPartitions when using that input")
            partitions = X
            test_available = True
        else:
            censored = censoring_masks(censored)
            sequence_targets = self._preset == "sam_svae"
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
            test_available = test_data is not None
            test = validation if test_data is None else supervised_split(
                *test_data, self._window_size, terminal_only=True, sequence_targets=sequence_targets)
            partitions = SensorPartitions(
                train, validation, test,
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
        config = dict(self._config)
        if self._components:
            config["architectures"] = dict(config["architectures"], **self._components)
        if config["training"]["sampling"] in ("lstm", "graph") and not isinstance(X, SensorPartitions):
            config["preprocessing"] = dict(config.get("preprocessing", {}), complete_only=False)
        if config["training"]["sampling"] == "graph" and self._seed is not None:
            config["graph_seed"] = self._seed
        if "ensemble" in config and self._seed is not None:
            config["ensemble"] = dict(config["ensemble"], seed=self._seed)
        extractor = self._feature_extractor
        previously_frozen = set(self._stage_frozen)
        for parameter in previously_frozen:
            parameter.requires_grad_(True)
        trainable = {parameter for selection in self._components.values()
                     for module in projector_stages(selection) if isinstance(module, nn.Module)
                     for parameter in module.parameters() if parameter.requires_grad}
        try:
            trainer = make_trainer(self._preset, config, partitions, self._device, extractor, self._seed,
                                   initialize_network=self._initialize_network)
            trainer.fit()
        except Exception:
            for parameter in trainable:
                parameter.requires_grad_(parameter not in previously_frozen)
            raise
        self._stage_frozen = tuple(parameter for parameter in trainable if not parameter.requires_grad)
        self._trainer = trainer
        self._test_available = test_available
        self._shape = shape
        return self

    def predict(self, X=None, y=None, *, terminal=False):
        """Return forecasts in the original RUL units.

        Parameters
        ----------
        X : array-like or sequence of arrays, optional
            Model inputs with the same window and channel geometry as fit.
            Omit X to predict on an explicitly stored test split.
        y : array-like or sequence of arrays, optional
            Aligned observed targets used for evaluation, not prediction.
        terminal : bool, optional
            Select the final window of each trajectory. A trajectory matching
            estimator can still use the earlier windows to form its prediction.

        Returns
        -------
        dict
            Point or distributional outputs, plus representations and
            auxiliary forecasts where the model provides them. Supplying y
            includes aligned observations as y_true.
        """
        from rulforge.inference.prediction.loader import prediction_loader

        if self._trainer is None:
            raise RuntimeError("Call fit() before predict()")
        if X is None:
            if y is not None or terminal or not self._test_available:
                raise ValueError("Supply prediction features or provide test_data to fit()")
            return self._trainer.predict()
        if y is None:
            runs = sensor_runs(X, self._window_size)
            targets = [np.zeros(len(run), dtype=np.float32) for run in runs]
        else:
            runs, targets = supervised_split(X, y, self._window_size, terminal_only=True,
                                             sequence_targets=self._preset == "sam_svae")
        if terminal and self._preset != "similarity":
            runs, targets = [run[-1:] for run in runs], [target[-1:] for target in targets]
        if any(run.shape[1:] != self._shape for run in runs):
            raise ValueError("Prediction windows must match the fitted time and channel dimensions")
        result = self._trainer.predict(prediction_loader(self._trainer, runs, targets))
        if y is None:
            result.pop("y_true", None)
            for event in result.get("auxiliary", {}).values():
                event.pop("y_true", None)
        return result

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
        self._trainer.save_checkpoint(path)

    def load_checkpoint(self, path):
        """Load weights and training state into an initialized model.

        Parameters
        ----------
        path : str or path-like
            Trusted checkpoint path. Fit with matching architecture and input
            geometry before loading, so the model and trainer exist.

        Returns
        -------
        estimator
            This estimator with the restored training state.
        """
        if self._trainer is None:
            raise RuntimeError("Call fit() to initialize the network before loading a checkpoint")
        self._trainer.load_checkpoint(path)
        return self

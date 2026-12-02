"""Fit and predict interface shared by the survival RUL methods."""
import numpy as np
import torch
from torch import nn

from rulforge.core.training.checkpoint import load_trusted_checkpoint
from rulforge.core.training.seed import seed_training
from rulforge.components.survival.heads.survival_head import SurvivalHead
from rulforge.components._registry import build_encoder, build_regressor
from rulforge.core.device import select_device
from rulforge.data._inputs import sensor_runs
from rulforge.data.survival import survival_split
from rulforge.components.survival.distributions.residual import SurvivalDistribution
from rulforge.components.survival.losses.weibull import COX, DISCRETE_GRID
from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.generic.encoder_readout import _with_encoder_readout
from rulforge.methods._fitting import _resolve_learning_rate
from rulforge.methods.survival._training import SurvivalTrainer


class SurvivalRUL:
    """Fit a survival head with an interchangeable encoder and projector.

    Supply ``epochs``, ``batch_size`` and ``learning_rate`` for the optimization budget.
    The default encoder is the registered LSTM. ``encoder`` also accepts a
    named component configuration or an external PyTorch module.
    ``projector`` has the standard RULForge selection semantics. External
    modules can provide geometry via attributes or ``representation_size``.
    Raw trajectories are windowed with ``window_size``, or passed as already
    windowed arrays. ``bins`` is required by finite-grid methods.
    """
    _kind = None
    _losses = ()
    _reference = None
    _example_options = ""
    _default_optimizer = "adam"

    def __init__(self, *, epochs, batch_size, learning_rate=None, lr=None, encoder="lstm", projector="original", head=None,
                 representation_size=None, feature_extractor=None, window_size=None,
                 bins=None, optimizer=None, seed=0, device=None):
        if self._kind is None:
            raise TypeError("Instantiate a concrete survival formulation")
        for name, size in (("epochs", epochs), ("batch_size", batch_size)):
            if type(size) is not int or size <= 0:
                raise ValueError(name + " must be a positive integer")
        lr = _resolve_learning_rate(learning_rate, lr)
        if lr is None or not np.isfinite(lr) or lr <= 0:
            raise ValueError("learning_rate must be finite and positive")
        finite_grid = self._kind in DISCRETE_GRID
        if finite_grid and (type(bins) is not int or bins < 1):
            raise ValueError("Supply a positive integer bins for this formulation")
        if not finite_grid and bins is not None:
            raise ValueError("This formulation does not use time bins")
        if representation_size is not None and (type(representation_size) is not int or representation_size < 1):
            raise ValueError("representation_size must be a positive integer")
        optimizer = self._default_optimizer if optimizer is None else optimizer
        if optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        self._options = dict(epochs=epochs, batch_size=batch_size, lr=lr, bins=bins,
                             optimizer=optimizer, seed=seed)
        self._encoder = encoder
        self._projector = projector
        self._head = head
        self._feature_extractor = feature_extractor
        self._representation_size = representation_size
        self._device = select_device(device)
        self._window_size = window_size
        self._trainer = None

    @property
    def network(self):
        """The fitted PyTorch encoder, projector and head."""
        return None if self._trainer is None else self._trainer.model

    @property
    def history(self):
        """Epoch training loss, validation loss and maximum gradient magnitude."""
        return [] if self._trainer is None else self._trainer.history

    def _build(self, raw_shape):
        shape = raw_shape if self._feature_extractor is None else self._feature_extractor.output_shape(*raw_shape)
        encoder = self._encoder if isinstance(self._encoder, nn.Module) else build_encoder(
            self._encoder, window_shape=shape)

        encoder = _with_encoder_readout(encoder, self._projector)
        kind = getattr(encoder, "output_kind", None)
        known = getattr(encoder, "output_size", None)
        width = self._representation_size if self._representation_size is not None else known
        if kind not in (None, "vector", "transformer_vector") or width is None:
            raise ValueError("Use a vector encoder readout, or select a vector projector and declare its width")
        if known is not None and width != known:
            raise ValueError("representation_size disagrees with the encoder/projector output_size")
        size = self._options["bins"] or (1 if self._kind == "cox_ph" else 2)
        if self._head is None:
            head = SurvivalHead(width, size)
        elif isinstance(self._head, nn.Linear):
            if self._head.in_features != width or self._head.out_features != size:
                raise ValueError("The survival head must match the representation and formulation widths")
            head = self._head
        else:
            head = build_regressor(self._head, input_kind="vector", prediction_kind="survival_parameters",
                                   input_dim=width, output_dim=size)
        head.input_kind = kind or head.input_kind
        return EncodedRegressor(encoder, head, self._feature_extractor)

    def fit(self, X, y, *, landmark=None, validation_data=None):
        """Fit survival parameters from observed durations and event status.

        Parameters
        ----------
        X : array-like or sequence of arrays
            Chronological raw histories or prepared (windows, time, channels)
            arrays grouped by asset.
        y : SurvivalTarget or sequence of SurvivalTarget
            One target per asset with aligned landmark times and its observed
            endpoint, including whether the endpoint is a failure.
        landmark : float, optional
            Select each asset's window ending at this common time. Required
            by cohort objectives when there are multiple landmarks.
        validation_data : tuple, optional
            Held-out (X, y) pair with matching geometry. Asset identifiers
            must be disjoint from the training cohort.

        Returns
        -------
        estimator
            This estimator with trained weights, time support and any fitted
            baseline from the training split.
        """
        train = survival_split(X, y, self._window_size, landmark)
        validation = None
        shape = tuple(train["x"].shape[1:])
        if validation_data is not None:
            validation = survival_split(*validation_data, self._window_size, landmark)
            if set(train["asset_id"]).intersection(validation["asset_id"]):
                raise ValueError("Asset IDs must be disjoint across train and validation")
            if tuple(validation["x"].shape[1:]) != shape:
                raise ValueError("Window geometry must match across train and validation")
        seed_training(self._options["seed"])
        trainer = SurvivalTrainer(self._build(shape), self._kind, self._objective, self._options,
                                  self._device, train, validation)
        trainer.fit()
        self._trainer = trainer
        return self

    def predict(self, X, *, terminal=False):
        """Return point RUL and a survival distribution in original units.

        Parameters
        ----------
        X : array-like or sequence of arrays
            Windows with the fitted geometry, or raw histories if a window
            size was supplied.
        terminal : bool, optional
            Score the final prepared window for each trajectory.

        Returns
        -------
        dict
            A y_pred vector and a SurvivalDistribution.
        """
        return self._predict(X, terminal=terminal)

    def _predict(self, X, y=None, *, terminal=False, landmark=None):
        if self._trainer is None:
            raise RuntimeError("Call fit() or load_checkpoint() before predict()")
        data = None
        if y is not None:
            data = survival_split(X, y, self._window_size, landmark, terminal)
        if data is None:
            if landmark is not None:
                raise ValueError("Selecting a landmark requires aligned targets")
            runs = sensor_runs(X, self._window_size)
            x = np.concatenate([run[-1:] for run in runs] if terminal else runs)
        else:
            x = data["x"]
        fitted = self._trainer.fitted
        if tuple(x.shape[1:]) != fitted["shape"] or not np.isfinite(x).all():
            raise ValueError("Prediction windows must be finite and match the fitted input geometry")
        if data is not None and self._kind in COX + ("deephit",):
            if not (data["landmark"] == fitted["landmark"]).all():
                raise ValueError("Prediction targets must use the fitted landmark for this model")
        distribution = SurvivalDistribution(self._trainer.output(x), fitted)
        result = dict(y_pred=distribution.point(), distribution=distribution)
        if data is not None:
            result.update(y_true=data["duration"], censored=data["event"] == 0,
                          trajectory_ids=data["asset_id"], timestamps=data["landmark"])
        return result

    def evaluate(self, X, y, *, terminal=False, landmark=None, metrics=None):
        """Score residual survival predictions against observed outcomes.

        Parameters
        ----------
        X : array-like or sequence of arrays
            Evaluation trajectories with fitted window geometry.
        y : SurvivalTarget or sequence of SurvivalTarget
            Observed endpoint, event indicator and landmark times per asset.
        terminal : bool, optional
            Score each trajectory's final window.
        landmark : float, optional
            Select this common cohort landmark.
        metrics : sequence of str or None, optional
            Metric identifiers. None uses the evaluator defaults.

        Returns
        -------
        dict
            Evaluation report with values and applicability status.
        """
        from rulforge.evaluation import evaluate_predictions

        return evaluate_predictions(
            **self._predict(X, y, terminal=terminal, landmark=landmark), metrics=metrics)

    def save_checkpoint(self, path):
        """Save weights and fitted survival state.

        Parameters
        ----------
        path : str or path-like
            Destination checkpoint for a fitted estimator.

        Returns
        -------
        None
            Write weights and fitted survival state to the supplied path.
        """
        if self._trainer is None:
            raise RuntimeError("Call fit() before save_checkpoint()")
        self._trainer.save_checkpoint(path)

    def load_checkpoint(self, path):
        """Restore a trusted checkpoint into a matching constructor and encoder.

        Parameters
        ----------
        path : str or path-like
            Checkpoint with the same formulation, bins and component geometry.

        Returns
        -------
        estimator
            This estimator with fitted survival state restored. Supply new
            prediction input after restoration.
        """
        state = load_trusted_checkpoint(path, map_location=self._device)
        fitted = state["stage_state"]["survival"]
        if fitted["kind"] != self._kind:
            raise ValueError("Checkpoint formulation must match the current class")
        expected = None if fitted["edges"] is None else len(fitted["edges"]) - 1
        if expected != self._options["bins"]:
            raise ValueError("Checkpoint bin count must match the current constructor")
        trainer = SurvivalTrainer(self._build(fitted["shape"]), self._kind, self._objective,
                                  self._options, self._device)
        trainer._restore_checkpoint(state)
        trainer.model.eval()
        self._trainer = trainer
        return self

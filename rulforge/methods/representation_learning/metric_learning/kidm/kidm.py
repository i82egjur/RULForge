"""Conditioned Koopman degradation dynamics and a latent RUL readout.

Notes
-----
**kidm**

The KIDM preset uses the reconstruction training plan. Current fitting
backpropagates sensor reconstruction. Latent dynamics contribute validation
diagnostics, and a latent least-squares readout supplies RUL. The paper learns
controllable degradation dynamics. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Update the encoder and
decoder using reconstruction MSE. Inspect transition and observable errors
during validation. Fit an affine least-squares RUL readout from training
observables at prediction time.

The default components are model=kidm, encoder=koopman_lstm,
decoder=koopman_lstm, operator=conditioned_koopman. The configured loss slots
are supervised=mse, validation=mse, validation_prediction=mse,
validation_observable=mse. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.method_catalog`.

References
----------
Garmaev and Fink (2024), Deep Koopman Operator-based degradation modelling.
https://doi.org/10.1016/j.ress.2024.110351

"""

from rulforge.configs.model_configuration import resolve_option
from rulforge.methods._fitting import _FittableModel
from rulforge.methods._prediction import label_scale
from rulforge.methods._prediction_data import prediction_loader


from rulforge.components.representation_learning.metric_learning.kidm.kidm_network import _KIDMNetwork
from .._conditioned_plan import koopman_plan


class KIDM(_FittableModel):
    """Koopman-Inspired Degradation Model with an affine latent RUL readout.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    weight_decay : float or None
        Optimizer weight decay coefficient.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    control_dim : int or None
        Dimension of the operator-conditioning representation.
    hidden_dim : int or None
        Hidden width of the default network.
    observable_dim : int or None
        Dimension of the observable state on which the conditioned operator
        acts.
    obsdim : int or None
        Compatibility alias for ``observable_dim``.
    subsampling_step : int or None
        Step between retained points of a sampled trajectory.
    sigma : float or None
        Scale used by the KIDM dynamics pipeline.
    regressor_dropout : float or None
        Dropout probability in the default RUL prediction head.
    reg_dropout : float or None
        Compatibility alias for ``regressor_dropout``.
    scheduler_factor : float or None
        Multiplicative reduction applied to the learning rate on a
        validation plateau.
    scheduler_patience : int or None
        Number of epochs of stalled validation progress before reducing the
        learning rate.
    epochs : int or None
        Maximum number of supervised training epochs.
    batch_size : int or None
        Maximum number of observations in a training mini-batch.
    learning_rate : float or None
        Learning rate for the primary training stage.
    lr : float or None, optional
        Historical spelling of learning_rate for existing callers.
    seed : int
        Random seed for initialization and fitting.
    device : str or torch.device or None
        PyTorch device used for training and prediction. None uses the
        library's device selection.
    window_size : int or None
        Number of time steps in each window created from raw trajectories.
    feature_extractor : FeatureExtractor or None
        Sensor feature transformation applied to each window before learned
        encoding.
    encoder : str or torch.nn.Module
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    decoder : str or torch.nn.Module
        Built-in selection or initialized decoder satisfying the method's
        reconstruction or generation contract.
    """

    _stages = staticmethod(koopman_plan)

    def _prediction_data(self, trainer, runs, targets):
        return prediction_loader(trainer.hyperparameters, runs, targets,
                                 label_scale(trainer.loaders.scale), batched=False)

    def _forecast_split(self, trainer, loader, validation):
        reference = trainer.loaders.train[0]
        reference = getattr(reference, "labelled_reference", reference)
        if validation:
            loader = loader[1]
        forecast, target, latent = trainer.model.predict_RUL(reference, loader, return_representation=True)
        scale = label_scale(trainer.loaders.scale)
        return dict(y_pred=forecast * scale, y_true=target * scale, representations=latent)

    _preset = "kidm"

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, control_dim=None,
                 hidden_dim=None, obsdim=None, subsampling_step=None, sigma=None, reg_dropout=None,
                 scheduler_factor=None, scheduler_patience=None, epochs=None, batch_size=None, learning_rate=None, lr=None,
                 seed=0, device=None, window_size=None, feature_extractor=None, encoder="original",
                 projector="original", decoder="original",
                 observable_dim=None, regressor_dropout=None):
        observable_dim = resolve_option(observable_dim, obsdim, "observable_dim", "obsdim")
        regressor_dropout = resolve_option(regressor_dropout, reg_dropout, "regressor_dropout", "reg_dropout")
        if decoder is None:
            raise ValueError("KIDM requires a sensor decoder for reconstruction and transition validation")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                architecture=dict(
                    control_dim=control_dim,
                    hidden_dim=hidden_dim,
                    obsdim=observable_dim,
                    subsampling_step=subsampling_step,
                    sigma=sigma,
                    reg_dropout=regressor_dropout,
                ),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                ),
            ),
        )

    _network = _KIDMNetwork

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        sample = next(iter(data.train[0]))["x0"]
        length, channels = sample.shape[-2:]
        params = dict(config["architecture"], device=str(device), lr=config["lr"],
                      weight_decay=config["weight_decay"], early_stopping=config["early_stopping"],
                      window_size=length, horizon=data.train[0].horizon,
                      indim=length * channels, outdim=length * channels, n_epochs=config["epochs"],
                      n_features=channels)
        selections = config["architectures"]
        return _KIDMNetwork(params=params,
            feature_extractor=feature_extractor,
            selections=selections), {}

from rulforge.components.representation_learning.metric_learning.kidm.kidm_network import _KIDMNetwork

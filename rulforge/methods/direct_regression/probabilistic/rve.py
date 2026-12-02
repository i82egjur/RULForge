"""RVE with a masked recurrent encoder and sampled latent readout."""
from rulforge.methods._options import deprecated_selector
from rulforge.components.generic.inference.distributions import sampled_forecast
from rulforge.core.inference.batches import collect_predictions
from functools import partial

from rulforge.core.tensors import paired_vectors
from rulforge.core.training.validation import batch_mean
from rulforge.methods.direct_regression.supervised import regression_stage
from rulforge.methods._fitting import _FittableModel

import torch.nn as nn

from rulforge.components._registry import build_encoder, build_regressor
from rulforge.components.generic.encoder_readout import _with_gaussian_readout


from rulforge.components.representation_learning.generative.recurrent.recurrent_network import RecurrentVAE


class RVE(_FittableModel):
    """Recurrent variational encoder with empirical predictive RUL draws.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    kl_weight : float or None
        Weight on the latent Gaussian Kullback–Leibler penalty.
    max_grad_norm : float or None
        Maximum gradient norm used for gradient clipping.
    hidden_dim : int or None
        Hidden width of the default network.
    latent_dim : int or None
        Dimension of the learned latent representation.
    readout_hidden_dim : int or None
        Hidden width of the recurrent estimator's default RUL readout.
    exponential_smoothing : bool or None
        Apply exponential smoothing separately within each input window.
    smoothing_span : int or None
        Span of exponential smoothing in time steps within each sensor
        window.
    draws : int or None
        Number of stochastic forward draws used for each prediction.
    optimizer_betas : sequence of float or None
        First- and second-moment decay coefficients for Adam.
    optimizer_eps : float or None
        Small denominator stabilizer in Adam.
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
    encoder : str or torch.nn.Module or None
        Built-in encoder selection or initialized network providing features
        to the prediction readout.
    backbone : str or torch.nn.Module or None
        Deprecated alias for encoder.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module
        Built-in selection or initialized prediction head that consumes the
        method's representation.
    """

    _preset = "rve"

    @staticmethod
    def _stages(trainer):
        def objective(model, batch, loss):
            x, y = batch
            prediction, mean, logvar = model(x, return_latent=True)
            return loss(*paired_vectors(prediction, y), mean, logvar)

        validate = batch_mean(trainer.loaders.validation,
                              partial(objective, loss=trainer.validation_loss), trainer.device)
        return (), (regression_stage(trainer, partial(objective, loss=trainer.regression_loss), validate),)

    def _forecast(self, model, loader, scale, device):
        draws = getattr(model, "rul_config", self._config)["inference"]["draws"]

        def batch(candidate, x, y):
            prediction, latent, _ = candidate(x, n_samples=draws, return_latent=True)
            return y, (latent.reshape(x.size(0), -1),), (prediction.reshape(-1, y.numel()),)

        return collect_predictions(model, loader, scale, device, batch, sampled_forecast)

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, kl_weight=None, max_grad_norm=None,
                 hidden_dim=None, latent_dim=None, readout_hidden_dim=None, exponential_smoothing=None,
                 smoothing_span=None, draws=None, optimizer_betas=None, optimizer_eps=None, epochs=None,
                 batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None,
                 encoder=None, projector="original", regressor="original", backbone=None):
        encoder = deprecated_selector(encoder, backbone, "encoder", "backbone")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                kl_weight=kl_weight,
                max_grad_norm=max_grad_norm,
                architecture=dict(
                    hidden_dim=hidden_dim,
                    latent_dim=latent_dim,
                    readout_hidden_dim=readout_hidden_dim,
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
                inference=dict(draws=draws),
                optimizer=dict(betas=optimizer_betas, eps=optimizer_eps),
            ),
        )

    _network = RecurrentVAE

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        channels = next(iter(data.train))[0].shape[-1]
        return RVE._rve_network(channels, feature_extractor=feature_extractor,
                                selections=config["architectures"], **config["architecture"]), {}



    @staticmethod
    def _rve_network(input_dim, hidden_dim=300, latent_dim=2, feature_extractor=None,
            selections=None, readout_hidden_dim=200):
        """Build the RVE architecture with the original initialization order."""
        channels = feature_extractor.output_channels(input_dim) if feature_extractor is not None else input_dim
        selections = selections or {}
        encoder_selection = selections.get("encoder", "masked_variational_lstm")
        encoder = build_encoder(
            encoder_selection, input_dim=channels, initialize=False,
            defaults=("masked_variational_lstm", dict(hidden_dim=hidden_dim, latent_dim=latent_dim)))
        backbone = encoder
        encoder = _with_gaussian_readout(encoder, selections.get("projector", "original"),
                                         "logvar_vector", latent_dim)
        regressor_selection = selections.get("regressor", "dense_column")
        regressor = build_regressor(
            regressor_selection, input_dim=encoder.output_size,
            input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(readout_hidden_dim,), activation="tanh")))
        if not isinstance(encoder_selection, nn.Module) and hasattr(backbone, "initialize_weights"):
            backbone.initialize_weights()
        if not isinstance(regressor_selection, nn.Module):
            for layer in regressor.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        return RecurrentVAE(encoder, regressor=regressor, feature_extractor=feature_extractor)


_rve_network = RVE._rve_network

"""RVE with a masked recurrent encoder and sampled latent readout."""
from rulforge.models._fitting import _FittableModel

import torch.nn as nn

from rulforge.architectures.registry import build_encoder, build_regressor
from rulforge.models.encoder_readout import _with_gaussian_readout


from rulforge.models.variational.components.recurrent_network import RecurrentVAE


class RVE(_FittableModel):
    """Recurrent variational encoder with empirical predictive RUL draws."""

    _preset = "rve"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, kl_weight=None, max_grad_norm=None,
                 hidden_dim=None, latent_dim=None, readout_hidden_dim=None, exponential_smoothing=None,
                 smoothing_span=None, draws=None, optimizer_betas=None, optimizer_eps=None, epochs=None,
                 batch_size=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None,
                 encoder="original", projector="original", regressor="original"):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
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

"""Direct convolutional point regression.

A convolutional encoder maps each sensor window into a normalized feature
vector. The dense head fits observed RUL with norm-based RMSE and validation
uses root mean squared error. Encoder, projection and readout components
can be supplied to CNN at construction.
"""

from ..._fitting import _FittableModel


from rulforge.models.direct_regression.cnn.cnn_network import CNNRUL

from rulforge.training.strategies.optimization.standard import Standard


class CNN(_FittableModel):
    """Deterministic convolutional RUL baseline."""

    _preset = "vae"

    def __init__(self, *, evaluation_batch_size=None, num_layers=None, base_filters=None, latent_dim=None,
                 dropout=None, early_stopping=None, kernel_size=None, exponential_smoothing=None,
                 smoothing_span=None, epochs=None, batch_size=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder=None, projector="original",
                 regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                num_layers=num_layers,
                base_filters=base_filters,
                latent_dim=latent_dim,
                dropout=dropout,
                early_stopping=early_stopping,
                kernel_size=kernel_size,
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
            ),
        )

    _network = CNNRUL

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        sample, _ = next(iter(data.train))
        length, channels = sample.shape[1:]
        selections = config["architectures"]
        model = CNNRUL(in_channels=channels,
            seq_len=length,
            lr=config["lr"],
            encoder=config["encoder"],
            feature_extractor=feature_extractor,
            selections=selections,
            normalize_embeddings=True,
            **{key: config[key] for key in
                                      ("num_layers", "kernel_size", "base_filters", "latent_dim", "dropout")})
        return model, dict(
            optimization_strategy=Standard(lambda _: model.configure_optimizers()),
            fine_tuning_strategy=lambda net: list(net.encoder.parameters()) + list(net.regressor.parameters()))


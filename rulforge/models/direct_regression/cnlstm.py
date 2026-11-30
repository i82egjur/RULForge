"""Direct regression RUL methods."""

from .._fitting import _FittableModel


from rulforge.models.direct_regression._composition import _preset_regressor

from rulforge.models.direct_regression._composition import _initialize_catalog_regressor


class CNLSTM(_FittableModel):
    """Convolutional and recurrent RUL regression."""

    _preset = "CNLSTM"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, convolution_layers=None,
                 convolution_width=None, recurrent_widths=None, projection_shape=None,
                 dense_widths=None, dropout=None, normalize_rul=None, step=None, optimizer_eps=None,
                 epochs=None, batch_size=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None, encoder=None, projector="original", regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                architecture=dict(
                    convolution_layers=convolution_layers,
                    convolution_width=convolution_width,
                    recurrent_widths=recurrent_widths,
                    projection_shape=projection_shape,
                    dense_widths=dense_widths,
                    dropout=dropout,
                ),
                preprocessing=dict(normalize_rul=normalize_rul, step=step),
                optimizer=dict(eps=optimizer_eps),
            ),
        )

    _network = _preset_regressor

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_catalog_regressor(config, loaders, device, extractor,
                                        network=type(self)._network, preset={'preset': 'CNLSTM'})

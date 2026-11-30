from .._fitting import _FittableModel


from rulforge.models.direct_regression._composition import _preset_regressor

from rulforge.models.direct_regression._composition import _initialize_catalog_regressor


class InceptionTime(_FittableModel):
    """Inception-style temporal convolutional RUL regression."""

    _preset = "InceptionTime"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, nb_filters=None, use_residual=None,
                 use_bottleneck=None, depth=None, kernel_size=None, bottleneck_size=None,
                 inception_number=None, normalize_rul=None, step=None, epochs=None, batch_size=None,
                 lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder=None,
                 projector="original", regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                architecture=dict(
                    nb_filters=nb_filters,
                    use_residual=use_residual,
                    use_bottleneck=use_bottleneck,
                    depth=depth,
                    kernel_size=kernel_size,
                    bottleneck_size=bottleneck_size,
                    inception_number=inception_number,
                ),
                preprocessing=dict(normalize_rul=normalize_rul, step=step),
            ),
        )

    _network = _preset_regressor

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_catalog_regressor(config, loaders, device, extractor,
                                        network=type(self)._network, preset={'preset': 'InceptionTime'})

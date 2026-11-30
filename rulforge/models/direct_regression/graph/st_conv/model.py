from ...._fitting import _FittableModel


from rulforge.models.direct_regression.graph.st_conv.st_conv import STConv

from rulforge.training.graph import _initialize_graph


class STConv(_FittableModel):
    """STConv graph RUL regression."""

    _preset = "ST_Conv"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, num_nodes=None, time_length=None,
                 kernel_size=None, weight_decay=None, epochs=None, batch_size=None, lr=None, seed=0,
                 device=None, window_size=None, feature_extractor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                architecture=dict(
                    num_nodes=num_nodes,
                    time_length=time_length,
                    kernel_size=kernel_size,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = STConv

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

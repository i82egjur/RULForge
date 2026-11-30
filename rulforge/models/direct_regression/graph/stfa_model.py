from ..._fitting import _FittableModel


from rulforge.models.direct_regression.graph.stfa import STFA

from rulforge.training.graph import _initialize_graph


class STFA(_FittableModel):
    """STFA graph RUL regression."""

    _preset = "STFA"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, sensor_adjacency=None, patch_size=None,
                 num_patch=None, num_nodes=None, hidden_dim=None, output_dim=None,
                 encoder_hidden_dim=None, num_heads=None, dropout=None, weight_decay=None, epochs=None,
                 batch_size=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                sensor_adjacency=sensor_adjacency,
                architecture=dict(
                    patch_size=patch_size,
                    num_patch=num_patch,
                    num_nodes=num_nodes,
                    hidden_dim=hidden_dim,
                    output_dim=output_dim,
                    encoder_hidden_dim=encoder_hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = STFA

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

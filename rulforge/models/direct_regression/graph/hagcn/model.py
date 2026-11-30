from ...._fitting import _FittableModel


from rulforge.models.direct_regression.graph.hagcn.hagcn import HAGCN

from rulforge.training.graph import _initialize_graph


class HAGCN(_FittableModel):
    """HAGCN graph RUL regression."""

    _preset = "HAGCN"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, patch_size=None, num_patch=None,
                 hidden_dim=None, encoder_hidden_dim=None, output_dim=None, dropout=None, pool_nodes=None,
                 weight_decay=None, alpha=None, epochs=None, batch_size=None, lr=None, seed=0,
                 device=None, window_size=None, feature_extractor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                architecture=dict(
                    patch_size=patch_size,
                    num_patch=num_patch,
                    hidden_dim=hidden_dim,
                    encoder_hidden_dim=encoder_hidden_dim,
                    output_dim=output_dim,
                    dropout=dropout,
                    pool_nodes=pool_nodes,
                ),
                graph_training=dict(weight_decay=weight_decay, alpha=alpha),
            ),
        )

    _network = HAGCN

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

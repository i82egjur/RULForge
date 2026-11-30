from ...._fitting import _FittableModel


from rulforge.models.direct_regression.graph.stagnn.stagnn import STAGNN

from rulforge.training.graph import _initialize_graph


class STAGNN(_FittableModel):
    """STAGNN graph RUL regression."""

    _preset = "STAGNN"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, num_nodes=None, time_length=None,
                 hidden_dim=None, output_dim=None, num_heads=None, threshold=None, dropout=None,
                 weight_decay=None, epochs=None, batch_size=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None):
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
                    hidden_dim=hidden_dim,
                    output_dim=output_dim,
                    num_heads=num_heads,
                    threshold=threshold,
                    dropout=dropout,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = STAGNN

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

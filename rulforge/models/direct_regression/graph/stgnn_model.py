from ..._fitting import _FittableModel


from rulforge.models.direct_regression.graph.stgnn import STGNN

from rulforge.training.graph import _initialize_graph


class STGNN(_FittableModel):
    """STGNN graph RUL regression."""

    _preset = "STGNN"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, patch_size=None, num_patch=None,
                 num_nodes=None, hidden_dim=None, K=None, top_k=None, weight_decay=None, epochs=None,
                 batch_size=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None):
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
                    num_nodes=num_nodes,
                    hidden_dim=hidden_dim,
                    K=K,
                    top_k=top_k,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = STGNN

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

from ...._fitting import _FittableModel


from rulforge.models.direct_regression.graph.hiercorrpool.hiercorrpool import HierCorrPool

from rulforge.training.graph import _initialize_graph


class HierCorrPool(_FittableModel):
    """HierCorrPool graph RUL regression."""

    _preset = "HierCorrPool"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, patch_size=None, num_patch=None,
                 input_dim=None, hidden_dim=None, embedding_dim=None, num_nodes=None,
                 encoder_conv_kernel=None, num_nodes_out=None, cnn_kernel=None, cnn_dropout=None,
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
                    patch_size=patch_size,
                    num_patch=num_patch,
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    embedding_dim=embedding_dim,
                    num_nodes=num_nodes,
                    encoder_conv_kernel=encoder_conv_kernel,
                    num_nodes_out=num_nodes_out,
                    cnn_kernel=cnn_kernel,
                    cnn_dropout=cnn_dropout,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = HierCorrPool

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

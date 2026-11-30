"""Spatial and temporal graph architectures for sensor-window regression."""

from ...._fitting import _FittableModel


from rulforge.models.direct_regression.graph.astgcnn.astgcnn import ASTGCNN

from rulforge.training.graph import _initialize_graph


class ASTGCNN(_FittableModel):
    """ASTGCNN graph RUL regression."""

    _preset = "ASTGCNN"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, num_nodes=None, time_length=None,
                 encoder_out_dim=None, output_dim=None, K=None, tcn_kernel=None, weight_decay=None,
                 epochs=None, batch_size=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None, projector="original", regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, projector=projector, regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                architecture=dict(
                    num_nodes=num_nodes,
                    time_length=time_length,
                    encoder_out_dim=encoder_out_dim,
                    output_dim=output_dim,
                    K=K,
                    tcn_kernel=tcn_kernel,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = ASTGCNN

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

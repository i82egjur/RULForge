from ...._fitting import _FittableModel


from rulforge.models.direct_regression.graph.fc_stgnn.fc_stgnn import FCSTGNN

from rulforge.training.graph import _initialize_graph


class FCSTGNN(_FittableModel):
    """FCSTGNN graph RUL regression."""

    _preset = "FC_STGNN"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, patch_size=None, num_patch=None,
                 encoder_time_out=None, encoder_hidden_dim=None, encoder_out_dim=None,
                 encoder_conv_kernel=None, hidden_dim=None, num_sequential=None, num_node=None,
                 num_windows=None, pooling_choice=None, decay=None, moving_window=None, stride=None,
                 positional_dropout=None, max_positions=None, encoder_dropout=None, weight_decay=None,
                 epochs=None, batch_size=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None):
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
                    encoder_time_out=encoder_time_out,
                    encoder_hidden_dim=encoder_hidden_dim,
                    encoder_out_dim=encoder_out_dim,
                    encoder_conv_kernel=encoder_conv_kernel,
                    hidden_dim=hidden_dim,
                    num_sequential=num_sequential,
                    num_node=num_node,
                    num_windows=num_windows,
                    pooling_choice=pooling_choice,
                    decay=decay,
                    moving_window=moving_window,
                    stride=stride,
                    positional_dropout=positional_dropout,
                    max_positions=max_positions,
                    encoder_dropout=encoder_dropout,
                ),
                graph_training=dict(weight_decay=weight_decay),
            ),
        )

    _network = FCSTGNN

    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_graph(config, loaders, device, extractor,
                                        network=type(self)._network)

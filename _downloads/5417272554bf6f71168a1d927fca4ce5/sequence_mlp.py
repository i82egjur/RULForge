"""Time-distributed dense reconstruction of sensor sequences."""
from torch import nn

from rulforge.components.generic.layers.dense_layers import dense_layers
from rulforge.components.generic.decoders.base import BaseDecoder


class MLPDecoder(nn.Sequential, BaseDecoder):
    """Map each latent time step to an aligned sensor vector.

    Latent and output widths describe the final axis of (B, T, D). Hidden
    widths, activation and dropout configure the shared time-distributed
    network. The output affine layer preserves the reconstruction scale.
    An optional container name preserves a checkpoint's parameter prefix.
    """

    input_kind = 'sequence'
    output_kind = 'sensor_sequence'

    def __init__(self, latent_dim, output_dim, hidden_dims=(20, 28), activation="relu",
                 dropout=0.5, dropout_last=False, container_name=None):
        operations = dense_layers(latent_dim, hidden_dims, output_dim, activation,
                                  dropout, dropout_last=dropout_last)
        if container_name is None:
            super().__init__(*operations.values())
        else:
            super().__init__()
            self.add_module(container_name, nn.Sequential(*operations.values()))
        self.latent_dim = latent_dim
        self.output_dim = output_dim

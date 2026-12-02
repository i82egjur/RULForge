"""Transposed-convolution decoder for sensor-window reconstruction."""
from torch import nn
from rulforge.components.generic.layers.convolution_geometry import (
    alternating_convolution_length,
    causal_padding,
)
from rulforge.components.generic.layers.dropout_1d import Dropout1dCompat
from rulforge.components.generic.decoders.base import BaseDecoder
from rulforge.components.generic.decoders.convolutional.unflatten import DeFlatten


class TemporalConvDecoder(BaseDecoder):
    """Decode a latent vector with transposed temporal convolutions.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    base_filters : int
        Width of the convolutional channel dimension.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    num_layers : int
        Number of stacked layers or blocks.
    latent_dim : int
        Number of latent coordinates.
    seq_len : int
        Number of time steps expected per sequence.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    """

    input_kind = 'vector'
    output_kind = 'channel_first_window'
    def __init__(
        self,
        in_channels,
        base_filters,
        kernel_size,
        num_layers,
        latent_dim,
        seq_len,
        dropout,
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.in_channels = in_channels
        self.base_filters = base_filters
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.dropout = dropout

        self.layers = self._build_decoder()

    @property
    def padding(self):
        """Return the convolution padding for the configured kernel.

        Returns
        -------
        tuple of int
            Left and right convolution padding in samples.
        """
        return causal_padding(self.kernel_size)

    def _build_decoder(self):
        max_filters = min(self.num_layers * self.base_filters, 64)
        reduced_seq_len = alternating_convolution_length(self.seq_len, self.num_layers, self.kernel_size)
        flat_dim = reduced_seq_len * max_filters

        sequence = [
            nn.Linear(self.latent_dim, flat_dim),
            nn.BatchNorm1d(flat_dim),
            nn.ReLU(True),
            DeFlatten(reduced_seq_len, max_filters),
        ]
        for i in range(self.num_layers - 1, 0, -1):
            in_filters = min((i + 1) * self.base_filters, 64)
            out_filters = min(i * self.base_filters, 64)
            use_padding = i % 2 == 1
            sequence.extend(self._build_conv_layer(in_filters, out_filters, use_padding))

        sequence.extend(
            [
                nn.ConvTranspose1d(self.base_filters, self.in_channels, self.kernel_size),
                nn.Tanh(),
            ]
        )

        return nn.Sequential(*sequence)

    def _build_conv_layer(self, in_filters, out_filters, use_padding):
        layer = []
        if use_padding:
            layer.extend(
                [
                    nn.ConstantPad1d(self.padding, 0.0),
                    nn.Conv1d(in_filters, out_filters, self.kernel_size, bias=False),
                ]
            )
        else:
            layer.append(
                nn.ConvTranspose1d(in_filters, out_filters, self.kernel_size, bias=False)
            )
        layer.extend(
            [
                nn.BatchNorm1d(out_filters),
                nn.ReLU(True),
                Dropout1dCompat(p=self.dropout),
            ]
        )

        return layer

    def forward(self, inputs):
        """Apply the layer to the supplied inputs.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating latent vectors of shape (batch, latent_dim).

        Returns
        -------
        torch.Tensor
            Reconstructed signal of shape (batch, in_channels, seq_len).
        """
        outputs = inputs
        for m in self.layers:
            outputs = m(outputs)

        return outputs


# Preserve the historical import and serialized class reference.
Decoder = TemporalConvDecoder

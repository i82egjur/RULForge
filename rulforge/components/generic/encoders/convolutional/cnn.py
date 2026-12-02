"""Convolutional encoders for fixed-length sensor windows."""
import torch
from torch import nn
from rulforge.components.generic.layers.dropout_1d import Dropout1dCompat
from rulforge.components.generic.projectors.flatten import Flatten
from rulforge.components.generic.layers.convolution_geometry import (
    alternating_convolution_length,
    causal_padding,
)
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.feature_sequential import FeatureSequential


class TemporalConvEncoder(BaseEncoder):
    """Encode time-major sensor windows with a 1D convolution stack.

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
    norm_outputs : bool
        Normalize encoder embeddings along the feature axis.
    """

    output_kind = "vector"
    feature_kind = "channel_first_sequence"

    def __init__(
        self,
        in_channels,
        base_filters,
        kernel_size,
        num_layers,
        latent_dim,
        seq_len,
        dropout,
        norm_outputs,
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()


        self.in_channels = in_channels
        self.base_filters = base_filters
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.output_size = self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.dropout = dropout
        self.norm_outputs = norm_outputs

        self.layers = self._build_encoder()

    @property
    def padding(self):
        """Return the convolution padding for the configured kernel.

        Returns
        -------
        tuple of int
            Left and right convolution padding in samples.
        """
        return causal_padding(self.kernel_size)

    def _build_encoder(self):
        sequence = [
            nn.Conv1d(self.in_channels, self.base_filters, self.kernel_size, bias=False),
            nn.BatchNorm1d(self.base_filters),
            nn.ReLU(True),
        ]
        for i in range(1, self.num_layers):
            in_filters = min(i * self.base_filters, 64)
            out_filters = min((i + 1) * self.base_filters, 64)
            use_padding = i % 2 == 1
            sequence.extend(self._build_conv_layer(in_filters, out_filters, use_padding))

        reduced_length = alternating_convolution_length(self.seq_len, self.num_layers, self.kernel_size)
        self.feature_size = min(self.num_layers * self.base_filters, 64)
        flat_dim = reduced_length * self.feature_size
        return FeatureSequential(*sequence, Flatten(), nn.Linear(flat_dim, self.latent_dim),
                                 feature_end=len(sequence))

    def _build_conv_layer(self, in_filters, out_filters, use_padding):
        layer = []
        if use_padding:
            layer.append(nn.ConstantPad1d(self.padding, 0.0))
        layer.extend(
            [
                nn.Conv1d(in_filters, out_filters, self.kernel_size, bias=False),
                nn.BatchNorm1d(out_filters),
                nn.ReLU(True),
                Dropout1dCompat(p=self.dropout)
            ]
        )

        return layer

    def encode_features(self, inputs):
        """Return the channel-first convolutional map before flattening.

        Parameters
        ----------
        inputs : torch.Tensor
            Sensor windows arranged as (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Convolutional output of shape (batch, filters, encoded_time).
        """
        return self.layers.encode_features(inputs.transpose(1, 2).contiguous())

    def forward(self, inputs):

        """Encode each time-major signal window into a latent vector.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating time-major windows of shape (batch, seq_len, in_channels).

        Returns
        -------
        torch.Tensor
            Latent vectors of shape (batch, latent_dim).
        """
        outputs = self.layers(inputs.transpose(1, 2).contiguous())
        if self.norm_outputs:
            outputs = outputs / torch.norm(outputs, dim=1, keepdim=True)

        return outputs


# Preserve the historical import and serialized class reference.
Encoder = TemporalConvEncoder

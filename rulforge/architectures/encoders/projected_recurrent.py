"""Keras-layout recurrent encoders for time-major sensor windows.

Adapted from the CeRULEo catalog at revision
1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc (MIT).
See third_party/licenses/CeRULEo-MIT.txt for the upstream notice.
"""
import torch
from torch import nn

from rulforge.architectures.components.convolution import Flatten
from rulforge.architectures.components.keras_compat import (
    CatalogBatchNorm, CatalogBiLSTM, CatalogLSTM, RegularizedLinear, SameConv1d,
    SameConv2d, TemporalAverage, TemporalChannels, WindowShape, glorot, normalized_relu,
)
from rulforge.architectures.regressors.dense import activation_layer, dense_hidden_layers


def _lstm_layers(input_width, widths, recurrent_dropout=0.):
    for index, width in enumerate(widths):
        yield CatalogLSTM(input_width, width, index < len(widths) - 1, recurrent_dropout)
        input_width = width


class _SequenceProjection(nn.Sequential):
    def __init__(self, input_size, hidden_size, dropout):
        self.hidden_size = tuple(hidden_size)
        layers = dense_hidden_layers(input_size, (hidden_size[0] * hidden_size[1],), "relu",
                                    dropout, initializer=glorot)
        super().__init__(*layers.values())

    def forward(self, x):
        return super().forward(x).reshape(x.size(0), *self.hidden_size)


def conv_projected_lstm(input_shape, n_conv_layers, initial_convolutional_size,
                        layers_recurrent, hidden_size, dense_layer_size, dropout,
                        kernel_size, pool_size, dense_activation):
    """Encode pooled convolutional features with a projected LSTM sequence.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    n_conv_layers, initial_convolutional_size : int
        Number of pooled stages and first-stage filters. Later stages double
        the width.
    layers_recurrent : sequence of int
        LSTM widths. The last layer returns its final state.
    hidden_size : tuple of int
        Time and feature dimensions of the projected recurrent sequence.
    dense_layer_size : int
        Width of the final feature vector.
    dropout : float
        Elementwise dropout after projection, recurrence and the dense layer.
    kernel_size, pool_size : int
        Temporal SAME convolution kernel and VALID pooling stride and width.
    dense_activation : str
        Activation of the final feature vector.
    """
    shape = WindowShape(input_shape)
    length, channels = shape.input_shape
    if type(n_conv_layers) is not int or n_conv_layers < 0:
        raise ValueError("n_conv_layers must be a nonnegative integer")
    if len(hidden_size) != 2 or any(type(v) is not int or v < 1 for v in hidden_size):
        raise ValueError("hidden_size must be two positive integers")
    if any(type(v) is not int or v < 1 for v in (initial_convolutional_size, dense_layer_size, pool_size)):
        raise ValueError("Convolution, dense and pool widths must be positive integers")
    if length < pool_size ** n_conv_layers:
        raise ValueError("CNLSTM requires at least {} effective time steps".format(pool_size ** n_conv_layers))
    operations = [shape, TemporalChannels()]
    filters = initial_convolutional_size
    for _ in range(n_conv_layers):
        operations.extend((SameConv1d(channels, filters, kernel_size), nn.ReLU(), nn.MaxPool1d(pool_size)))
        length, channels, filters = length // pool_size, filters, filters * 2
    operations.extend((TemporalChannels(), Flatten(),
                       _SequenceProjection(length * channels, hidden_size, dropout)))
    operations.extend(_lstm_layers(hidden_size[1], layers_recurrent))
    width = layers_recurrent[-1] if layers_recurrent else hidden_size[0] * hidden_size[1]
    operations.extend((nn.Dropout(dropout), Flatten()))
    operations.extend(dense_hidden_layers(width, (dense_layer_size,), dense_activation, dropout,
                                          initializer=glorot).values())
    encoder = nn.Sequential(*operations)
    encoder.output_size = dense_layer_size
    return encoder


def catalog_lstm(input_shape, layers_lstm, layers_dense, recurrent_dropout,
                 fallback_width, dense_activation):
    """Encode with Keras-style recurrent dropout and optional shared dense layers.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    layers_lstm : sequence of int
        Sequence layer widths. With multiple widths, the final width also
        sizes the final-state layer.
    layers_dense : sequence of int
        Widths of shared affine layers after recurrence.
    recurrent_dropout : float
        Gate-wise recurrent dropout held constant across each sequence.
    fallback_width : int
        Final-state width when zero or one recurrent width is supplied.
    dense_activation : str
        Activation applied after each shared affine layer.
    """
    shape = WindowShape(input_shape)
    if any(type(v) is not int or v < 1 for v in (*layers_lstm, *layers_dense)):
        raise ValueError("LSTM and dense widths must be positive integers")
    widths = (*layers_lstm, layers_lstm[-1]) if len(layers_lstm) > 1 else (fallback_width,)
    operations = [shape, *_lstm_layers(shape.input_shape[1], widths, recurrent_dropout)]
    operations.extend(dense_hidden_layers(widths[-1], layers_dense, dense_activation,
                                          initializer=glorot).values())
    encoder = nn.Sequential(*operations)
    encoder.output_size = layers_dense[-1] if layers_dense else widths[-1]
    return encoder


class _ResidualShrinkage(nn.Module):
    """Soft-threshold each sensor's residual with a learned relative threshold."""

    def __init__(self, channels, l2):
        super().__init__()
        self.residual = nn.Sequential(*[
            layer
            for _ in range(2)
            for layer in (CatalogBatchNorm(1), nn.ReLU(), SameConv2d(1, 1, (1, 1)))
        ])
        self.threshold = nn.Sequential(glorot(nn.Linear(channels, channels)),
                                       CatalogBatchNorm(channels), nn.ReLU(),
                                       RegularizedLinear(channels, channels, l2),
                                       nn.Sigmoid())

    def forward(self, x):
        # x is (batch, sensors, time), while the 2D path has one filter channel.
        residual = self.residual(x.transpose(1, 2).unsqueeze(1)).squeeze(1).transpose(1, 2)
        magnitude = residual.abs()
        average = magnitude.mean(dim=-1)
        threshold = (average * self.threshold(average)).unsqueeze(-1)
        excess = magnitude - threshold
        positive = torch.where(excess >= 0, excess, torch.zeros_like(excess))
        return x + residual.sign() * positive


class ResidualShrinkageLSTM(nn.Module):
    """Fuse bidirectional temporal features and pooled residual shrinkage maps.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape with at least four time steps.
    convolutional_kernels : sequence of int
        SAME temporal kernel widths of the two pooled stages.
    recurrent_width : int
        Hidden width of each LSTM direction.
    dense_dimension : int
        Width of the fused feature vector.
    dense_activation : str
        Activation of the fused feature vector.
    l2 : float
        Kernel penalty coefficient for the learned threshold.
    """

    def __init__(self, input_shape, convolutional_kernels, recurrent_width, dense_dimension,
                 dense_activation, l2):
        super().__init__()
        self.check_shape = WindowShape(input_shape)
        length, channels = self.check_shape.input_shape
        if length < 4:
            raise ValueError("MSWRLRCN requires at least four effective time steps")
        first_kernel, second_kernel = convolutional_kernels
        self.output_size = dense_dimension

        def conv_block(kernel):
            return nn.Sequential(*normalized_relu(SameConv1d(channels, channels, kernel)),
                                 nn.MaxPool1d(2))

        self.first = conv_block(first_kernel)
        self.second = nn.Sequential(conv_block(second_kernel), _ResidualShrinkage(channels, l2),
                                    TemporalAverage())
        self.first_recurrence = CatalogBiLSTM(channels, recurrent_width)
        bidirectional_width = 2 * recurrent_width
        self.fused_recurrence = nn.Sequential(
            CatalogBiLSTM(1, recurrent_width, True), nn.Softsign(),
            CatalogBiLSTM(bidirectional_width, recurrent_width, True), nn.Softsign(),
            CatalogBiLSTM(bidirectional_width, recurrent_width), nn.Softsign(),
            *dense_hidden_layers(bidirectional_width, (dense_dimension,), dense_activation,
                                 initializer=glorot).values())

    def forward(self, x):
        first = self.first(self.check_shape(x).transpose(1, 2))
        pooled = self.second(first)
        recurrent = self.first_recurrence(first.transpose(1, 2))
        return self.fused_recurrence(torch.cat((recurrent, pooled), dim=1).unsqueeze(-1))

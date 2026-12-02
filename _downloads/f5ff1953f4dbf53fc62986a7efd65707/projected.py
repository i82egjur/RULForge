"""Keras-layout recurrent encoders for time-major sensor windows.

Adapted from the CeRULEo catalog at revision
1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc (MIT).
See third_party/licenses/CeRULEo-MIT.txt for the upstream notice.
"""
from torch import nn

from rulforge.components.generic.projectors.flatten import Flatten
from rulforge.components.generic.layers.lstm import CatalogLSTM
from rulforge.components.generic.layers.same_conv_1d import SameConv1d
from rulforge.components.generic.layers.temporal_channels import TemporalChannels
from rulforge.components.generic.layers.window_shape import WindowChannels, WindowShape
from rulforge.components.generic.layers.initialization import glorot
from rulforge.components.generic.layers.dense_layers import dense_hidden_layers
from rulforge.components.generic.projectors.sequence import SequenceProjection
from rulforge.components.generic.layers.feature_sequential import FeatureSequential


class RecurrentProjection:
    @staticmethod
    def _lstm_layers(input_width, widths, recurrent_dropout=0.):
        for index, width in enumerate(widths):
            yield CatalogLSTM(input_width, width, index < len(widths) - 1, recurrent_dropout)
            input_width = width

    @staticmethod
    def recurrent_projection(input_dim, recurrent_widths, dense_widths, dense_activation,
                             recurrent_dropout=0., *, window_size=None, projection_shape=None, convolution_layers=0,
                             convolution_width=None, kernel_size=None, pool_size=None, dropout=None):
        """Construct Keras-compatible LSTM stages and a Glorot dense projection.

        The input has shape (batch, time, input_dim). Earlier recurrent stages return
        sequences and the last stage returns its final state. Recurrent dropout
        uses the Keras gate masks. Dense widths, activation and elementwise
        dropout determine the final vector.

        window_size is required for convolutional sequence projection or for
        flattening directly into the dense readout when there are no recurrent
        stages. When projection_shape is supplied, transpose for convolution
        and pooling, flatten it in time-major order, and project it to a new
        (time, channels) sequence. The configured convolution stages use SAME
        padding, double the filter count per stage and pool with VALID geometry.
        This path also applies dropout and flattening after the recurrent stack.
        """
        if window_size is None and (projection_shape is not None or not recurrent_widths):
            raise ValueError("This recurrent projection requires window_size")
        channels, length = input_dim, window_size
        shape = WindowChannels(channels) if length is None else WindowShape((length, channels))
        operations = [shape]
        if any(type(width) is not int or width < 1 for width in (*recurrent_widths, *dense_widths)):
            raise ValueError("LSTM and dense widths must be positive integers")
        if type(convolution_layers) is not int or convolution_layers < 0:
            raise ValueError("n_conv_layers must be a nonnegative integer")
        if convolution_layers and projection_shape is None:
            raise ValueError("Convolution stages require a sequence projection shape")
        if projection_shape is not None:
            if len(projection_shape) != 2 or any(type(v) is not int or v < 1 for v in projection_shape):
                raise ValueError("hidden_size must be two positive integers")
            if convolution_layers:
                if any(type(v) is not int or v < 1 for v in (convolution_width, pool_size, kernel_size)):
                    raise ValueError("Convolution, pool and kernel widths must be positive integers")
                minimum = pool_size ** convolution_layers
                if length < minimum:
                    raise ValueError("Convolutional projection requires at least {} effective time steps".format(minimum))
            operations.append(TemporalChannels())
            filters = convolution_width
            for _ in range(convolution_layers):
                operations.extend((SameConv1d(channels, filters, kernel_size),
                                   nn.ReLU(), nn.MaxPool1d(pool_size)))
                length, channels, filters = length // pool_size, filters, filters * 2
            operations.extend((TemporalChannels(), Flatten(),
                               SequenceProjection(length * channels, projection_shape, dropout)))
            length, channels = projection_shape

        operations.extend(RecurrentProjection._lstm_layers(channels, recurrent_widths, recurrent_dropout))
        width = recurrent_widths[-1] if recurrent_widths else length * channels
        feature_end = len(operations)
        if projection_shape is not None:
            if dropout is not None:
                operations.append(nn.Dropout(dropout))
            operations.append(Flatten())
        elif not recurrent_widths:
            operations.append(Flatten())
        operations.extend(dense_hidden_layers(width, dense_widths, dense_activation, dropout,
                                              initializer=glorot).values())
        encoder = FeatureSequential(*operations, feature_end=feature_end,
                                    feature_kind="vector" if recurrent_widths else "sequence",
                                    feature_size=width if recurrent_widths else channels)
        encoder.output_size = dense_widths[-1] if dense_widths else width
        encoder.output_kind = "vector"
        return encoder


_lstm_layers = RecurrentProjection._lstm_layers
recurrent_projection = RecurrentProjection.recurrent_projection

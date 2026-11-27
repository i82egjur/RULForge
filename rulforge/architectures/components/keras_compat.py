"""PyTorch 1.0.1 primitives for the CeRULEo Keras catalog ports.

Adapted operations follow the CeRULEo source and Keras layer contracts.
See third_party/licenses/CeRULEo-MIT.txt for the upstream notice.
"""
import torch
from torch import nn
from torch.nn import functional as F
from rulforge.losses.regularization import kernel_l2


def glorot(module):
    """Initialize a convolution or affine layer with Glorot uniform and zero bias."""
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def _same_padding(size):
    left = (size - 1) // 2
    return left, size - 1 - left


class SameConv1d(nn.Conv1d):
    """Apply stride-one SAME convolution to (batch, channels, time)."""

    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, bias=bias)
        self.same_padding = _same_padding(kernel_size)
        glorot(self)

    def forward(self, x):
        return super().forward(F.pad(x, self.same_padding) if any(self.same_padding) else x)


class WindowShape(nn.Module):
    """Require a nonempty tensor with the configured (time, channels) axes."""

    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = tuple(input_shape)
        if len(self.input_shape) != 2 or any(type(v) is not int or v < 1 for v in self.input_shape):
            raise ValueError("input_shape must be two positive integers (time, channels)")

    def forward(self, x):
        if x.dim() != 3 or not x.size(0) or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError("Expected (batch, {}, {}), received {}".format(
                *self.input_shape, tuple(x.shape)))
        return x


class TemporalChannels(nn.Module):
    """Transpose time and channel axes of a three-dimensional tensor."""

    def forward(self, x):
        return x.transpose(1, 2)


class CatalogLSTM(nn.Module):
    """Run a Keras-layout LSTM with a single bias vector per direction.

    Parameters
    ----------
    input_size : int
        Width of the final axis of (batch, time, features).
    hidden_size : int
        Number of units per direction.
    return_sequences : bool, optional
        Return (batch, time, width) when true, or (batch, width) otherwise.
    recurrent_dropout : float, optional
        Drop probability for hidden-state inputs. Each gate gets its own
        per-example mask, held fixed across time for one training forward.
    reverse : bool, optional
        Process the sequence from its last step and realign sequence output.
    """

    def __init__(self, input_size, hidden_size, return_sequences=False,
                 recurrent_dropout=0., reverse=False):
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("LSTM widths must be positive integers")
        if not 0. <= recurrent_dropout < 1.:
            raise ValueError("recurrent_dropout must be in [0, 1)")
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences
        self.recurrent_dropout = recurrent_dropout
        self.reverse = reverse
        self.input_projection = glorot(nn.Linear(input_size, 4 * hidden_size))
        self.recurrent_projection = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        nn.init.orthogonal_(self.recurrent_projection.weight)
        with torch.no_grad():
            self.input_projection.bias[hidden_size:2 * hidden_size].fill_(1.)

    def forward(self, inputs):
        projected = self.input_projection(inputs)
        if self.reverse:
            projected = projected.flip((1,))
        hidden = cell = projected.new_zeros((inputs.size(0), self.hidden_size))
        masks = None
        if self.training and self.recurrent_dropout:
            masks = [F.dropout(torch.ones_like(hidden), p=self.recurrent_dropout, training=True)
                     for _ in range(4)]
            weights = self.recurrent_projection.weight.chunk(4, dim=0)
        outputs = []
        for step in projected.unbind(dim=1):
            if masks is None:
                i, f, g, o = (step + self.recurrent_projection(hidden)).chunk(4, dim=-1)
            else:
                i, f, g, o = (term + F.linear(hidden * mask, weight)
                              for term, mask, weight in zip(step.chunk(4, dim=-1), masks, weights))
            cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
            hidden = o.sigmoid() * cell.tanh()
            if self.return_sequences:
                outputs.append(hidden)
        if not self.return_sequences:
            return hidden
        sequence = torch.stack(outputs, dim=1)
        return sequence.flip((1,)) if self.reverse else sequence


class CatalogBatchNorm(nn.Module):
    """Normalize axis 1 using Keras population moments and running statistics.

    Parameters
    ----------
    channels : int
        Width of the normalized channel axis. All other axes contribute to
        the batch moments, including singleton batches.
    """

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x):
        broadcast = (1, x.size(1)) + (1,) * (x.dim() - 2)
        if self.training:
            rows = x.transpose(0, 1).contiguous().view(x.size(1), -1)
            mean = rows.mean(dim=1)
            var = (rows - mean.unsqueeze(1)).pow(2).mean(dim=1)
            with torch.no_grad():
                self.running_mean.mul_(0.99).add_(0.01, mean)
                self.running_var.mul_(0.99).add_(0.01, var)
        else:
            mean, var = self.running_mean, self.running_var
        return ((x - mean.view(broadcast)) * (var + 0.001).rsqrt().view(broadcast)
                * self.weight.view(broadcast) + self.bias.view(broadcast))


def normalized_relu(convolution):
    """Return convolution, catalog batch normalization and ReLU in execution order."""
    return convolution, CatalogBatchNorm(convolution.out_channels), nn.ReLU()


class TemporalAverage(nn.Module):
    """Global average-pool a (batch, channels, time) tensor."""

    def forward(self, x):
        return x.mean(dim=-1)


class SameConv2d(nn.Conv2d):
    """Apply stride-one SAME convolution to (batch, channels, height, width)."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)
        self.same_padding = _same_padding(kernel_size[1]) + _same_padding(kernel_size[0])
        glorot(self)

    def forward(self, x):
        return super().forward(F.pad(x, self.same_padding) if any(self.same_padding) else x)


class CatalogBiLSTM(nn.Module):
    """Concatenate two independently initialized LSTM directions on the last axis."""

    def __init__(self, input_size, hidden_size, return_sequences=False):
        super().__init__()
        self.forward_lstm = CatalogLSTM(input_size, hidden_size, return_sequences)
        self.backward_lstm = CatalogLSTM(input_size, hidden_size, return_sequences, reverse=True)

    def forward(self, x):
        return torch.cat((self.forward_lstm(x), self.backward_lstm(x)), dim=-1)


class RegularizedLinear(nn.Linear):
    """Apply an affine transformation with a separate kernel L2 objective."""

    def __init__(self, in_features, out_features, coefficient):
        super().__init__(in_features, out_features)
        if not 0 <= coefficient < float("inf"):
            raise ValueError("The L2 coefficient must be finite and nonnegative")
        self.coefficient = coefficient
        glorot(self)

    def regularization_loss(self):
        """Return the training penalty for the kernel alone."""
        return kernel_l2(self.weight, self.coefficient)

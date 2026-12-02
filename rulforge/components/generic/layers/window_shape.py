from torch import nn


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

"""Shared validation and hidden layers for fixed-window encoders."""
from torch import nn

from rulforge.components.generic.encoders.base import BaseEncoder


_ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh,
                "leaky_relu": nn.LeakyReLU}


class _WindowEncoder(BaseEncoder):
    """Apply a fixed-layout feature stack to a configured sensor window."""

    output_kind = "vector"
    _convolution_layout = "time_major"

    def __init__(self, input_shape, activation, dropout, bias):
        super().__init__()
        self.input_shape = tuple(input_shape)
        if len(self.input_shape) != 2 or any(type(n) is not int or n < 1 for n in self.input_shape):
            raise ValueError("input_shape must contain positive time and sensor dimensions")
        if activation not in _ACTIVATIONS or not 0 <= dropout < 1 or type(bias) is not bool:
            raise ValueError("Invalid activation, dropout or bias")
        self.activation = _ACTIVATIONS[activation]

    def _validate(self, x):
        if x.dim() != 3 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError("Expected windows shaped (batch, {}, {})".format(*self.input_shape))

    def _format(self, x):
        self._validate(x)
        if self._convolution_layout == "image":
            x = x.unsqueeze(1)
        elif self._convolution_layout == "channel_first":
            x = x.transpose(1, 2)
        return x

    @property
    def feature_kind(self):
        return getattr(self.layers, "feature_kind", "vector")

    @property
    def feature_size(self):
        return getattr(self.layers, "feature_size", self.output_size)

    def encode_features(self, x):
        """Return the fixed-window features before the output projection."""
        encode = getattr(self.layers, "encode_features", self.layers)
        return encode(self._format(x))

    def forward(self, x):
        """Validate window geometry and return the configured feature vector.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). The last
            two dimensions must match the configured input_shape.

        Returns
        -------
        torch.Tensor
            Embedding of shape (batch, output_size), one vector per window.
        """
        return self.layers(self._format(x))

    @staticmethod
    def _hidden(layer, activation, dropout=0):
        return [layer, *([nn.Dropout(dropout)] if dropout else []), activation()]

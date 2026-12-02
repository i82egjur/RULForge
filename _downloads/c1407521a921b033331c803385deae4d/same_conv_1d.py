from torch import nn

from rulforge.components.generic.layers.convolution_geometry import pad_if_needed, same_padding
from rulforge.components.generic.layers.initialization import LayerInitialization


class SameConv1d(nn.Conv1d):
    """Apply stride-one SAME convolution to (batch, channels, time)."""

    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, bias=bias)
        self.same_padding = same_padding(kernel_size)
        LayerInitialization.glorot(self)

    def forward(self, x):
        return super().forward(pad_if_needed(x, self.same_padding))

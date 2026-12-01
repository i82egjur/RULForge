from torch import nn
from rulforge.components.generic.layers.initialization import LayerInitialization
from rulforge.components.generic.layers.convolution_geometry import pad_if_needed, same_padding


class SameConv2d(nn.Conv2d):
    """Apply stride-one SAME convolution to (batch, channels, height, width)."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)
        self.same_padding = same_padding(kernel_size[1]) + same_padding(kernel_size[0])
        LayerInitialization.glorot(self)

    def forward(self, x):
        return super().forward(pad_if_needed(x, self.same_padding))

from torch import nn
from torch.nn import functional as F
from ...components.initialization import LayerInitialization
from ...components.convolution_geometry import ConvolutionGeometry


class SameConv2d(nn.Conv2d):
    """Apply stride-one SAME convolution to (batch, channels, height, width)."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)
        self.same_padding = ConvolutionGeometry._same_padding(kernel_size[1]) + ConvolutionGeometry._same_padding(kernel_size[0])
        LayerInitialization.glorot(self)

    def forward(self, x):
        return super().forward(F.pad(x, self.same_padding) if any(self.same_padding) else x)

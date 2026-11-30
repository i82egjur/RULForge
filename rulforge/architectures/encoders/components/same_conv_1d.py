from torch import nn

from ...components.convolution_geometry import ConvolutionGeometry
from torch.nn import functional as F
from ...components.initialization import LayerInitialization


class SameConv1d(nn.Conv1d):
    """Apply stride-one SAME convolution to (batch, channels, time)."""

    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, bias=bias)
        self.same_padding = ConvolutionGeometry._same_padding(kernel_size)
        LayerInitialization.glorot(self)

    def forward(self, x):
        return super().forward(F.pad(x, self.same_padding) if any(self.same_padding) else x)

from torch import nn
from rulforge.components.generic.layers.initialization import LayerInitialization
from rulforge.components.generic.layers.convolution_geometry import pad_if_needed, same_padding


class SameConv2d(nn.Conv2d):
    """Apply stride-one SAME convolution.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : tuple of int
        Pair of positive spatial kernel widths (height, width).
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size)
        self.same_padding = same_padding(kernel_size[1]) + same_padding(kernel_size[0])
        LayerInitialization.glorot(self)

    def forward(self, x):
        """Convolve the input with zero padding to preserve its extent.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (batch, channels, height, width).

        Returns
        -------
        torch.Tensor
            Output with the same time or spatial extent and out_channels channels.
        """
        return super().forward(pad_if_needed(x, self.same_padding))

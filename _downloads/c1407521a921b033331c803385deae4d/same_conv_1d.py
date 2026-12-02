from torch import nn

from rulforge.components.generic.layers.convolution_geometry import pad_if_needed, same_padding
from rulforge.components.generic.layers.initialization import LayerInitialization


class SameConv1d(nn.Conv1d):
    """Apply stride-one SAME convolution.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Positive temporal kernel width.
    bias : bool, optional
        Add a learned per-output-channel bias.
    """

    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__(in_channels, out_channels, kernel_size, bias=bias)
        self.same_padding = same_padding(kernel_size)
        LayerInitialization.glorot(self)

    def forward(self, x):
        """Convolve the input with zero padding to preserve its extent.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Output with the same time or spatial extent and out_channels channels.
        """
        return super().forward(pad_if_needed(x, self.same_padding))

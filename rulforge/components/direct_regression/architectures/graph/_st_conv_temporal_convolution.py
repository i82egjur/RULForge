import torch.nn as nn
import torch.nn.functional as F


# import torch_geometric.nn as pyg_nn
# from torch_geometric.utils import from_scipy_sparse_matrix
class CNNLayer(nn.Module):
    """Convolve and activate a channel-first time sequence.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of channels produced by the layer.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    stride : int or sequence of int
        Step between successive windows or kernel positions. Default is ``1``.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        """See the class documentation for initialization parameters."""
        super(CNNLayer, self).__init__()
        # padding = ((stride - 1) * 1 + kernel_size - stride) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0, stride=stride)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        # x = torch.transpose(x, -1,-2)
        """Apply temporal convolution, normalization and activation.

        Parameters
        ----------
        x : torch.Tensor
            Floating temporal features of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Activated tensor of shape (batch, out_channels, output_time).
        """
        padding = self.conv.kernel_size[0] - 1
        x = self.conv(F.pad(x, (padding // 2, padding - padding // 2)))
        x = self.bn(x)
        # x = torch.transpose(x, -1,-2)

        return F.relu(x)

import torch
import torch.nn as nn


class GatingMechanism(nn.Module):
    """Gate temporal convolution features using the original signal channels.

    Parameters
    ----------
    num_channels : int
        Width of the convolutional channel dimension.
    out_channels : int
        Number of channels produced by the layer.
    """
    def __init__(self, num_channels, out_channels):
        """See the class documentation for initialization parameters."""
        super(GatingMechanism, self).__init__()
        self.theta = nn.Linear(num_channels, out_channels)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, tcn_output):
        """Multiply temporal features by a learned tanh gate.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).
        tcn_output : torch.Tensor
            Temporal convolution features matching the shape of the projected gate.

        Returns
        -------
        torch.Tensor
            Gated features with the same shape as tcn_output.
        """
        z = torch.tanh(self.theta(x) + self.bias)

        return z * tcn_output

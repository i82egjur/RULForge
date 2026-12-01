"""Graph constructions and layers shared by multiple RUL architectures."""

from torch import nn


class Chomp1d(nn.Module):
    """Remove right-hand convolution padding along the time axis.

    Parameters
    ----------
    chomp_size : int
        Number of trailing time steps to remove.
    """
    def __init__(self, chomp_size):
        """See the class documentation for initialization parameters."""
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        """Remove the configured number of trailing time steps.

        Parameters
        ----------
        x : torch.Tensor
            Floating channel-first sequences of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Channel-first sequences with chomp_size fewer time steps.
        """
        return x[:, :, :-self.chomp_size].contiguous()

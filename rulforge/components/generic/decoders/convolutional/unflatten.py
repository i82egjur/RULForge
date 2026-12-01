"""Reshape and channel-dropout layers for convolutional networks."""

from torch import nn


class DeFlatten(nn.Module):
    """Reshape each vector into a channel-first sequence.

    Parameters
    ----------
    seq_len : int
        Number of time steps expected per sequence.
    num_channels : int
        Width of the convolutional channel dimension.
    """
    def __init__(self, seq_len, num_channels):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.seq_len = seq_len
        self.num_channels = num_channels

    def forward(self, inputs):
        """Restore the channel and time axes of each input vector.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating vectors of shape (batch, num_channels * seq_len).

        Returns
        -------
        torch.Tensor
            View of shape (batch, num_channels, seq_len).
        """
        return inputs.view(-1, self.num_channels, self.seq_len)

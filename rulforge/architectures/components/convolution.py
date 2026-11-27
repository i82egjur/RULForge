"""Reshape and channel-dropout layers for convolutional networks."""
from torch import nn


def alternating_convolution_length(seq_len, num_layers, kernel_size):
    """Compute the latent time axis of the alternating-pad CNN and decoder."""
    return seq_len - num_layers // 2 * (kernel_size - kernel_size % 2)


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


class Flatten(nn.Module):
    """Flatten all nonbatch axes into one feature vector."""
    def forward(self, x):
        """Flatten all axes after the batch axis.

        Parameters
        ----------
        x : torch.Tensor
            Batched tensor with one or more nonbatch axes.

        Returns
        -------
        torch.Tensor
            Flattened representation with shape (batch, features).
        """
        return x.contiguous().view(x.size(0), -1)

class Dropout1dCompat(nn.Dropout2d):
    """Drop whole input channels independently during training.

    Parameters
    ----------
    p : float, default=0.5
        Channel drop probability in [0, 1].
    inplace : bool, default=False
        Write the result into the input storage when enabled.

    Notes
    -----
    Add a singleton spatial axis to use the spatial dropout implementation
    in PyTorch 1.0.1, then remove that axis.
    """
    def forward(self, x):
        # (B, C, T) -> (B, C, T, 1)
        """Apply channel dropout to a time series without changing its shape.

        Parameters
        ----------
        x : torch.Tensor
            Floating channel-first sequences of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Tensor of shape (batch, channels, time).
        """
        x = x.unsqueeze(-1)
        x = super().forward(x)
        return x.squeeze(-1)

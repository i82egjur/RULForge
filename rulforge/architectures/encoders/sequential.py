"""Bidirectional GRU with separate temporal attention in each direction."""
import torch
from torch import nn


class SAMBiGRU(nn.Module):
    """Produce forward and backward GRU contexts for sequential latent inference.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    """
    def __init__(self, input_dim, hidden_dim=128):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.output_size = hidden_dim
        self.att_forward = nn.Linear(input_dim, 1)
        self.gru_forward = nn.GRU(input_dim, hidden_dim, batch_first=True)
        backward_width = input_dim + hidden_dim
        self.att_backward = nn.Linear(backward_width, 1)
        self.gru_backward = nn.GRU(backward_width, hidden_dim, batch_first=True)

    def forward(self, x):
        """Encode forward and backward sequence context.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).

        Returns
        -------
        tuple of torch.Tensor
            Forward and backward contexts, both (batch, time, hidden_dim).
        """
        weighted_input = torch.softmax(self.att_forward(x), dim=1) * x
        forward, _ = self.gru_forward(weighted_input)
        combined = torch.cat([forward, weighted_input], dim=-1)
        weighted_context = torch.softmax(self.att_backward(combined), dim=1) * combined
        backward, _ = self.gru_backward(torch.flip(weighted_context, dims=[1]))
        return forward, torch.flip(backward, dims=[1])

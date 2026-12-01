import torch
from torch import nn
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.encoders.recurrent.gru_layer import GRUEncoder


class SAMBiGRU(BaseEncoder):
    """Produce forward and backward GRU contexts for sequential latent inference.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    """

    output_kind = 'bidirectional_sequence'
    def __init__(self, input_dim, hidden_dim=128):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.output_size = hidden_dim
        self.att_forward = nn.Linear(input_dim, 1)
        self.gru_forward = GRUEncoder(input_dim, hidden_dim)
        backward_width = input_dim + hidden_dim
        self.att_backward = nn.Linear(backward_width, 1)
        self.gru_backward = GRUEncoder(backward_width, hidden_dim)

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
        forward, weighted_input = self._attend_and_encode(x, self.att_forward, self.gru_forward)
        combined = torch.cat([forward, weighted_input], dim=-1)
        backward, _ = self._attend_and_encode(combined, self.att_backward, self.gru_backward,
                                              reverse=True)
        return forward, backward

    @staticmethod
    def _attend_and_encode(x, attention, gru, *, reverse=False):
        weighted = torch.softmax(attention(x), dim=1) * x
        sequence, _ = gru(weighted.flip((1,)) if reverse else weighted)
        return (sequence.flip((1,)) if reverse else sequence), weighted

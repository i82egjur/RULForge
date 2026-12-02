"""Learned pooling of encoder representations."""
import torch
from torch import nn

from rulforge.components.generic.projectors.sequence_kinds import SEQUENCE_KINDS
from rulforge.components.generic.projectors.base import BaseProjector


class SelfAttentionPooling(BaseProjector):
    """Pool time steps with learned additive attention.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    return_weights : bool
        Return the singleton-time context and weights by default. Set False
        to return the context as a (batch, input_size) vector.
    """
    input_kind = SEQUENCE_KINDS
    _preserves_width = True
    output_kind = "attention_context"

    def __init__(self, input_size, attention_size, return_weights=True):
        """See the class documentation for initialization parameters."""
        super(SelfAttentionPooling, self).__init__()
        self.input_size = input_size
        self.return_weights = return_weights
        if not return_weights:
            self.output_kind = "vector"
        self.attention = nn.Linear(input_size, attention_size)
        self.linear = nn.Linear(attention_size, 1, bias=False)

    def forward(self, x):
        """Pool the sequence over time with learned attention weights.

        Parameters
        ----------
        x : torch.Tensor or tuple
            Floating outputs of shape (batch, time, input_size) or a native
            recurrent result with this sequence in the first position.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Pooled vector (batch, input_size) when return_weights is False.
            Otherwise, context (batch, 1, input_size) and weights (batch, time).
        """
        x = self.temporal_sequence(x)
        scores = self.linear(torch.tanh(self.attention(x))).squeeze(-1)
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights.unsqueeze(1), x)
        if getattr(self, "return_weights", True):
            return output, attention_weights
        return output.squeeze(1)

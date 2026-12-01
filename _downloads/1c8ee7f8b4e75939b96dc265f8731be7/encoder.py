"""Attention encoder for the trajectory health indicator."""
from torch import nn

from rulforge.components.generic.layers.multi_head_attention import MultiHeadSelfAttention
from rulforge.components.generic.layers.multi_head_attention import apply_attention_layers
from rulforge.components.generic.encoders.base import BaseEncoder


class SimilarityEncoder(nn.ModuleList, BaseEncoder):
    """Encode a sensor sequence with masked self-attention layers.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    """

    output_kind = 'masked_sequence'
    def __init__(self, input_dim, hidden_dims, num_heads, dropout=0.2):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.output_size = hidden_dims[-1]
        widths = [input_dim] + list(hidden_dims)
        for in_dim, out_dim in zip(widths[:-1], widths[1:]):
            heads = next(count for count in range(num_heads, 0, -1) if in_dim % count == 0)
            self.append(nn.Sequential(
                MultiHeadSelfAttention(in_dim, heads, dropout),
                nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.ReLU()))

    def forward(self, x, mask=None):
        """Encode sensor sequences with masked attention.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor values of shape (batch, time, input_dim).
        mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time), with true for retained
            observations. Default is ``None``.

        Returns
        -------
        torch.Tensor
            Encoded sequence of shape (batch, time, hidden_dims[-1]).
        """
        return apply_attention_layers(self, x, mask)

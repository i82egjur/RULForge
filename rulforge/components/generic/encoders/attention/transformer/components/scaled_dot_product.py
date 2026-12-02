import torch.nn as nn
import torch
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention with optional masking and dropout.

    Parameters
    ----------
    temperature : float
        Positive divisor of the attention dot products, typically the square
        root of the key width.
    attn_dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, temperature, attn_dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):

        """Attend to value vectors using scaled similarities between query and key
        vectors.

        Parameters
        ----------
        q : torch.Tensor
            Projected queries with trailing dimensions (queries, key_features).
        k : torch.Tensor
            Projected keys with trailing dimensions (keys, key_features).
        v : torch.Tensor
            Projected values with trailing dimensions (keys, value_features).
        mask : torch.Tensor or None
            Optional Boolean or byte attention mask, interpreted by the receiving
            layer. Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Context (batch, heads, queries, value_features) and weights (batch,
            heads, queries, keys).
        """
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))

        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)

        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)

        return output, attn

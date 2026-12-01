import torch.nn as nn
from rulforge.components.generic.encoders.attention.transformer.components.scaled_dot_product import ScaledDotProductAttention


class MultiHeadAttention(nn.Module):
    """Multi-head projection, attention and residual normalization.

    Parameters
    ----------
    n_head : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    d_model : int
        Width of the embedding.
    d_k : int
        Per-head width of the corresponding attention projection.
    d_v : int
        Per-head width of the corresponding attention projection.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)


    def forward(self, q, k, v, mask=None):

        """Project queries, keys and values and apply attention in each head.

        Parameters
        ----------
        q : torch.Tensor
            Queries of shape (batch, queries, d_model).
        k : torch.Tensor
            Keys of shape (batch, keys, d_model).
        v : torch.Tensor
            Values of shape (batch, keys, d_model).
        mask : torch.Tensor or None
            Optional Boolean or byte attention mask, interpreted by the receiving
            layer. Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Context (batch, queries, d_model) and weights (batch, heads, queries,
            keys).
        """
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.

        q, attn = self.attention(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        q += residual

        q = self.layer_norm(q)

        return q, attn

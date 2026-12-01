import math
import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadSelfAttention(nn.Module):
    """Attend over sequence positions with a configurable number of heads.

    Parameters
    ----------
    embed_dim : int
        Width of the embedding.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """
    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 dropout: float = 0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # learned projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        # layer norm for the residual
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """Project a sequence through masked multi-head self-attention.

        Parameters
        ----------
        x : torch.Tensor
            Floating embeddings of shape (batch, time, embed_dim).
        mask : torch.Tensor
            Boolean or byte mask of shape (batch, time), with true for retained
            observations. Default is ``None``.

        Returns
        -------
        torch.Tensor
            Residual-normalized sequence tensor with the same shape and dtype as x.
        """
        B, T, D = x.shape

        # project to multi-heads
        q = self.q_proj(x)  # [B, T, D]
        k = self.k_proj(x)
        v = self.v_proj(x)

        # reshape for heads
        # [B, T, num_heads, head_dim] -> [B, num_heads, T, head_dim]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1))  # [B, h, T, T]
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            # mask: [B, T] -> [B, 1, 1, T]
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # apply to values
        context = torch.matmul(attn, v)  # [B, h, T, head_dim]
        # reassemble heads -> [B, T, D]
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(context)
        out = self.dropout(out)

        # residual + layer norm
        return self.norm(x + out)


def apply_attention_layers(blocks, x, mask):
    """Apply attention layers.

    Parameters
    ----------
    blocks : iterable of torch.nn.Module
        Attention blocks applied sequentially.
    x : torch.Tensor
        Floating-point input to this layer.
    mask : torch.Tensor or None
        Boolean or byte mask of shape (batch, time), with true for retained
        observations.

    Returns
    -------
    torch.Tensor
        Processed sequence with preserved batch and time axes.
    """
    for block in blocks:
        for layer in block:
            x = layer(x, mask) if isinstance(layer, MultiHeadSelfAttention) else layer(x)
    return x


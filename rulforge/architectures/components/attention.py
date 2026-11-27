"""Attention layers for recurrent outputs and masked sequences."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class AdditiveAttentionForSeq(nn.Module):
    """Pool recurrent outputs using a projected sequence or recurrent state
    query.

    Parameters
    ----------
    num_hidden : int
        Width of the hidden representation.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    seq_len : int
        Number of time steps expected per sequence.
    query_source : {'state', 'sequence'}
        Choose whether the attention query comes from the recurrent state or
        the encoder sequence. Default is ``'state'``.
    """
    def __init__(self, num_hidden, attention_size, seq_len, query_source="state"):
        """See the class documentation for initialization parameters."""
        super(AdditiveAttentionForSeq, self).__init__()
        self.attention = nn.Linear(attention_size, 1)
        self.linear1 = nn.Linear(num_hidden, attention_size, bias=False)
        self.linear2 = nn.Linear(num_hidden, attention_size, bias=False)
        self.seq_len = seq_len
        self.query_source = query_source
        self.attention_weight = 0


    def forward(self, encoder_output, encoder_state):
        """Pool encoder time steps with the projected query and return attention
        weights.

        Parameters
        ----------
        encoder_output : torch.Tensor
            Encoder outputs of shape (batch, time, hidden).
        encoder_state : torch.Tensor
            Encoder hidden state of shape (layers, batch, hidden). Ignored for
            sequence queries.

        Returns
        -------
        tuple of torch.Tensor
            Pooled context (batch, 1, hidden) and attention weights (batch, time).
        """
        if self.query_source == "sequence":
            average_state = encoder_output.mean(dim=1, keepdim=True)
        else:
            average_state = encoder_state.mean(dim=0).unsqueeze(1)
        average_state = average_state.repeat(1, self.seq_len, 1)  # (bs,30,n_h)
        average_state = self.linear1(average_state)  # (bs,30,a_s)
        keys = self.linear2(encoder_output)  # (bs,30,a_s)
        added = average_state + keys  # (bs,30,a_s)
        scores = torch.tanh(added)  # (bs,30,a_s)
        scores = (self.attention(scores)).squeeze(-1)  # (bs,30)
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights.unsqueeze(1), encoder_output)
        self.attention_weight = attention_weights
        return output, attention_weights


class SelfConcatAttentionForSeq(nn.Module):
    """Compute additive attention from concatenated keys and queries.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    """
    def __init__(self, input_size, attention_size):
        """See the class documentation for initialization parameters."""
        super(SelfConcatAttentionForSeq, self).__init__()
        self.attention = nn.Linear(input_size*2, attention_size)
        self.linear = nn.Linear(attention_size, 1, bias=False)
        self.attention_weights = 0
    def forward(self, key, query, values):  # (bs, 30, 14)
        """Pool values over time using attention on the concatenated key and query.

        Parameters
        ----------
        key : torch.Tensor
            Floating sequence of shape (batch, time, input_size), concatenated
            across the feature axis.
        query : torch.Tensor
            Floating sequence of shape (batch, time, input_size), concatenated
            across the feature axis.
        values : torch.Tensor
            Floating values of shape (batch, time, value_features).

        Returns
        -------
        tuple of torch.Tensor
            Pooled values (batch, 1, value_features) and attention weights (batch,
            time).
        """
        concat = torch.cat((key, query), dim=-1)  # (bs,30,28)
        scores = torch.tanh(self.attention(concat))  # (bs,30,20)
        scores = (self.linear(scores)).squeeze(-1)  # (bs,30)
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights.unsqueeze(1), values)
        self.attention_weights = attention_weights
        #self.sum_attention_weights += attention_weights
        return output, attention_weights


class SelfAttentionPooling(nn.Module):
    """Pool time steps with learned additive attention.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    """
    def __init__(self, input_size, attention_size):
        """See the class documentation for initialization parameters."""
        super(SelfAttentionPooling, self).__init__()
        # No necesitas input_size * 2 si es para Self-Attention sobre la misma secuencia
        self.attention = nn.Linear(input_size, attention_size)
        self.linear = nn.Linear(attention_size, 1, bias=False)
        
    def forward(self, x):  # x shape: (bs, seq_len, input_size)
        # 1. Proyectamos el estado de cada paso para medir su importancia individual
        """Pool the sequence over time with learned attention weights.

        Parameters
        ----------
        x : torch.Tensor
            Floating recurrent outputs of shape (batch, time, input_size).

        Returns
        -------
        tuple of torch.Tensor
            Pooled sequence (batch, 1, input_size) and weights (batch, time).
        """
        scores = torch.tanh(self.attention(x))  # (bs, seq_len, attention_size)
        scores = self.linear(scores).squeeze(-1)  # (bs, seq_len)
        
        # 2. Normalizamos los scores con softmax a lo largo de la secuencia
        attention_weights = torch.softmax(scores, dim=-1)  # (bs, seq_len)
        
        # 3. Ponderamos los valores (x) según su importancia
        # (bs, 1, seq_len) x (bs, seq_len, input_size) -> (bs, 1, input_size)
        output = torch.bmm(attention_weights.unsqueeze(1), x)
        
        return output, attention_weights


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

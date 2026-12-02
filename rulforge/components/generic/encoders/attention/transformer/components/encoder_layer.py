''' Define the Layers '''

import torch.nn as nn
from rulforge.components.generic.encoders.attention.transformer.components.multi_head_attention import MultiHeadAttention
from rulforge.components.generic.encoders.attention.transformer.components.feed_forward import PositionwiseFeedForward


class EncoderLayer(nn.Module):
    """Transformer encoder block with attention and positionwise feed-forward
    layers.

    Parameters
    ----------
    d_model : int
        Width of the embedding.
    d_inner : int
        Hidden width of the feed-forward sublayer.
    n_head : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    d_k : int
        Per-head width of the corresponding attention projection.
    d_v : int
        Per-head width of the corresponding attention projection.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super(EncoderLayer, self).__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, slf_attn_mask=None):
        """Apply self-attention and the positionwise feed-forward sublayer.

        Parameters
        ----------
        enc_input : torch.Tensor
            Floating embeddings of shape (batch, time, d_model).
        slf_attn_mask : torch.Tensor or None
            Broadcast-compatible mask with zeros at disallowed attention positions.
            Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Embeddings (batch, time, d_model) and attention weights (batch, heads,
            time, time).
        """
        enc_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, mask=slf_attn_mask)
        enc_output = self.pos_ffn(enc_output)
        return enc_output, enc_slf_attn


''' Define the sublayers in encoder/decoder layer '''

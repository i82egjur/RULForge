import torch.nn as nn
from rulforge.components.generic.encoders.attention.transformer.components.encoder_layer import EncoderLayer


class Encoder(nn.Module):
    """Stack transformer blocks over an input embedding sequence.

    Parameters
    ----------
    n_layers : int
        Number of stacked layers or blocks.
    n_head : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    d_k : int
        Per-head width of the corresponding attention projection.
    d_v : int
        Per-head width of the corresponding attention projection.
    d_model : int
        Width of the embedding.
    d_inner : int
        Hidden width of the feed-forward sublayer.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    scale_emb : bool
        Multiply incoming embeddings by the square root of their width. Default
        is ``False``.
    """

    def __init__(
            self, n_layers, n_head, d_k, d_v,
            d_model, d_inner, dropout=0.1,scale_emb=False):

        """See the class documentation for initialization parameters."""
        super().__init__()

        # self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        # self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)

        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model

    def forward(self, src_seq, src_mask=None, return_attns=False):

        """Apply the self-attention stack and optionally collect its attention maps.

        Parameters
        ----------
        src_seq : torch.Tensor
            Floating embeddings of shape (batch, time, d_model).
        src_mask : torch.Tensor or None
            Broadcast-compatible mask with zeros at disallowed attention positions.
            Default is ``None``.
        return_attns : bool
            Return attention weights for each transformer layer as well as the
            encoded sequence. Default is ``False``.

        Returns
        -------
        torch.Tensor or tuple
            Encoded embeddings (batch, time, d_model). When return_attns is true,
            return the embeddings and the attention collection, currently an empty
            list.
        """
        enc_slf_attn_list = []

        # -- Forward
        enc_output = src_seq

        for enc_layer in self.layer_stack:
            enc_output, _ = enc_layer(enc_output, slf_attn_mask=src_mask)

        if return_attns:
            return enc_output, enc_slf_attn_list
        return enc_output

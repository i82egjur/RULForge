"""Mirrored attention decoder for the supervised health indicator."""
from torch import nn

from rulforge.components.generic.layers.multi_head_attention import MultiHeadSelfAttention
from rulforge.components.generic.layers.multi_head_attention import apply_attention_layers
from rulforge.components.generic.decoders.base import BaseDecoder


class SimilarityDecoder(nn.ModuleList, BaseDecoder):
    """Decode a health indicator sequence with masked self-attention layers.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    output_dim : int
        Number of output features.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    """

    input_kind = 'masked_sequence'
    output_kind = 'sensor_sequence'
    def __init__(self, latent_dim, output_dim, hidden_dims, num_heads, dropout=0.2):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        widths = [latent_dim] + list(reversed(hidden_dims)) + [output_dim]
        for in_dim, out_dim in zip(widths[:-1], widths[1:]):
            layers = [nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.Dropout(dropout), nn.ReLU()]
            if out_dim > 1:
                heads = next(count for count in range(num_heads, 0, -1) if out_dim % count == 0)
                layers.append(MultiHeadSelfAttention(out_dim, heads, dropout))
            self.append(nn.Sequential(*layers))

    def forward(self, x, mask=None):
        """Reconstruct sensor channels from the masked latent sequence.

        Parameters
        ----------
        x : torch.Tensor
            Floating latent values of shape (batch, time, latent_dim).
        mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time), with true for retained
            observations. Default is ``None``.

        Returns
        -------
        torch.Tensor
            Reconstruction of shape (batch, time, output_dim).
        """
        return apply_attention_layers(self, x, mask)

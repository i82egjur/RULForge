import torch.nn as nn
import torch
import math


class FixedPositionalEncoding(nn.Module):
    """Add fixed sinusoidal encodings to sequence embeddings.

    Parameters
    ----------
    d_model : int
        Width of the embedding.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    max_len : int
        Maximum supported number of positions in the encoding table. Default is
        ``1024``.
    scale_factor : float
        Multiplier on the fixed positional encoding. Default is ``1.0``.
    """

    def __init__(self, d_model, dropout=0.1, max_len=1024, scale_factor=1.0):
        """See the class documentation for initialization parameters."""
        super(FixedPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # positional encoding
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = scale_factor * pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)  # this stores the variable in the state_dict (used for non-trainable variables)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x):
        """Add scaled sinusoidal position encodings and apply dropout.

        Parameters
        ----------
        x : torch.Tensor
            the sequence fed to the positional encoder model (required).

        Returns
        -------
        torch.Tensor
            Position-encoded tensor of shape (batch, positions, d_model).
        """


        #x = x + self.pe[:x.size(0), :]
        x = x.permute(2,0,1)

        x = x + self.pe[:x.size(0),:]
        x = self.layer_norm(self.dropout(x))
        return x.transpose(0,1)

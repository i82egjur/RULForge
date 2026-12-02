import math
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Add sinusoidal positions along the patch sequence.

    Parameters
    ----------
    d_model : int
        Width of the embedding.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    max_len : int
        Maximum supported number of positions in the encoding table. Default is
        ``5000``.
    """

    def __init__(self, d_model, dropout, max_len=5000):
        """See the class documentation for initialization parameters."""
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             -(math.log(100.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):

        """Add fixed sinusoidal positions to the input and apply dropout.

        Parameters
        ----------
        x : torch.Tensor
            Floating embeddings of shape (batch, positions, d_model).

        Returns
        -------
        torch.Tensor
            Tensor with the shape of x after positions and dropout.
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

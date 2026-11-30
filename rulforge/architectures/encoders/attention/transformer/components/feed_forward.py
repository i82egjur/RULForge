import torch.nn as nn
import torch.nn.functional as F


class PositionwiseFeedForward(nn.Module):
    """Two affine layers with a ReLU, dropout and a normalized residual.

    Parameters
    ----------
    d_in : int
        Input and output width of the positionwise sublayer.
    d_hid : int
        Hidden width of the feed-forward sublayer.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, d_in, d_hid, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        """Apply the feed-forward sublayer to each position independently.

        Parameters
        ----------
        x : torch.Tensor
            Floating embeddings with d_in on the last axis, typically (batch, time,
            d_in).

        Returns
        -------
        torch.Tensor
            Computed embeddings with the same shape as x.
        """
        residual = x

        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)

        return x

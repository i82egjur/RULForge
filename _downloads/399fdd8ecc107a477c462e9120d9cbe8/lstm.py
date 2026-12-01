"""Recurrent readouts for latent sequences."""

from torch import nn
from rulforge.components.generic.regressors.base import BaseRegressor
from rulforge.components.generic.layers.native_lstm import native_lstm, run_lstm_stack


class RULRegressor(BaseRegressor):
    """Read a point RUL from the final state of a stacked LSTM.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates. Default is ``7``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    hidden_dim : int
        Width of the hidden representation. Default is ``32``.
    dense_dim : int or None
        Width of the corresponding hidden layer. Default is ``8``.
    """

    input_kind = 'sequence'
    prediction_kind = 'point_column'
    def __init__(self, latent_dim=7, dropout=0.5, hidden_dim=32, dense_dim=8):
        """See the class documentation for initialization parameters."""
        super(RULRegressor, self).__init__()

        self.input_size = latent_dim
        self.lstm1 = native_lstm(latent_dim, hidden_dim)
        self.lstm2 = native_lstm(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, dense_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_dim, 1)
        )

    def forward(self, z):
        # z: (batch, seq_len, latent_dim)
        """Predict point RUL from the final recurrent step.

        Parameters
        ----------
        z : torch.Tensor
            Floating latent sequence of shape (batch, time, latent_dim).

        Returns
        -------
        torch.Tensor
            Point RUL column of shape (batch, 1).
        """
        h = run_lstm_stack(z, (self.lstm1, self.lstm2), self.dropout)
        h = self.dropout(h[:, -1, :])

        return self.regressor(h)

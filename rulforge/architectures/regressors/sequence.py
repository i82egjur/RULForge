"""Recurrent readouts for latent sequences."""
from torch import nn


class RULRegressor(nn.Module):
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
    def __init__(self, latent_dim=7, dropout=0.5, hidden_dim=32, dense_dim=8):
        """See the class documentation for initialization parameters."""
        super(RULRegressor, self).__init__()

        self.lstm1 = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.lstm2 = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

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
        h, _ = self.lstm1(z)
        h = self.dropout(h)

        h, _ = self.lstm2(h)
        h = self.dropout(h[:, -1, :])

        return self.regressor(h)


class GRUReadout(nn.Module):
    """Read a point RUL and representation from the final GRU state.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``50``.
    """
    def __init__(self, input_dim, hidden_dim=50):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, 1)

    def with_representation(self, sequence):
        """Return point RUL and the final GRU state.

        Parameters
        ----------
        sequence : torch.Tensor
            Floating recurrent inputs of shape (batch, time, input_dim).

        Returns
        -------
        tuple of torch.Tensor
            Point RUL (batch, 1) and final state (batch, hidden_dim).
        """
        output, _ = self.gru(sequence)
        latent = output[:, -1]
        return self.linear(latent), latent

    def forward(self, sequence):
        """Predict RUL from the final GRU state.

        Parameters
        ----------
        sequence : torch.Tensor
            Floating recurrent inputs of shape (batch, time, input_dim).

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch, 1).
        """
        return self.with_representation(sequence)[0]

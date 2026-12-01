from torch import nn
from rulforge.components.generic.encoders.recurrent import GRUEncoder
from rulforge.components.generic.regressors.base import BaseRegressor


class GRUReadout(BaseRegressor):
    """Read a point RUL and representation from the final GRU state.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``50``.
    """

    input_kind = 'sequence'
    prediction_kind = 'point_column'
    def __init__(self, input_dim, hidden_dim=50):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.input_size = input_dim
        self.gru = GRUEncoder(input_dim, hidden_dim)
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
        _, states = self.gru(sequence)
        latent = self.gru.terminal(states)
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

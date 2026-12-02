"""Bidirectional GRU with separate temporal attention in each direction."""

from torch import nn
from rulforge.components.generic.projectors.last_state import LastState
from rulforge.components.generic.encoders.base import BaseEncoder


class GRUEncoder(nn.GRU, BaseEncoder):
    """Batch-first GRU with optional bidirectionality and terminal-state readout.

    Forward returns the full sequence and stacked layer states, as PyTorch
    GRU does. Use terminal(states) to concatenate the final layer directions.
    """

    output_kind = "gru_state"

    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.0, bidirectional=False):
        super().__init__(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                         dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.output_size = hidden_dim * (2 if bidirectional else 1)

    def terminal(self, states):
        """Return the final layer states as one vector per observation."""
        return LastState.select(states, self.bidirectional)

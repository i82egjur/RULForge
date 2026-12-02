"""Native batch-first GRU with configurable output readouts."""

from torch import nn
from rulforge.components.generic.projectors.last_state import LastState
from rulforge.components.generic.encoders.base import BaseEncoder


class GRUEncoder(nn.GRU, BaseEncoder):
    """Encode sensor windows with shape (batch, time, input_dim).

    Parameters
    ----------
    input_dim, hidden_dim : int
        Input width and hidden width per direction.
    num_layers : int, optional
        Number of stacked GRU layers.
    dropout : float, optional
        Dropout between successive recurrent layers.
    bidirectional : bool, optional
        Enable backward recurrence as a second independent direction.
    readout : {'state', 'sequence', 'terminal', 'directions'}, optional
        Return the native sequence/state tuple, the (B,T,D) sequence,
        the (B,D) terminal vector, or two (B,T,hidden_dim) directional
        sequences. Directional readout requires bidirectional recurrence.
    """

    output_kind = "gru_state"
    feature_kind = "gru_state"
    _readout_kinds = {"state": "gru_state", "sequence": "sequence", "terminal": "vector",
                      "directions": "bidirectional_sequence"}

    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.0, bidirectional=False,
                 *, readout="state"):
        if readout not in self._readout_kinds or (readout == "directions" and not bidirectional):
            raise ValueError("GRU readout {!r} is incompatible with bidirectional={!r}".format(
                readout, bidirectional))
        super().__init__(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                         dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.readout = readout
        self.output_kind = self._readout_kinds[readout]
        self.feature_size = hidden_dim * (2 if bidirectional else 1)
        self.output_size = hidden_dim if readout == "directions" else self.feature_size

    def encode_features(self, input, hx=None):
        """Return the native GRU sequence and layer states."""
        return super().forward(input, hx)

    def forward(self, input, hx=None):
        """Apply the configured readout to the native GRU result."""
        result = self.encode_features(input, hx)
        if self.readout == "state":
            return result
        sequence, states = result
        if self.readout == "terminal":
            return self.terminal(states)
        if self.readout == "directions":
            return sequence.split(self.hidden_size, dim=-1)
        return sequence

    def terminal(self, states):
        """Return the final layer states as one vector per observation."""
        return LastState.select(states, self.bidirectional)

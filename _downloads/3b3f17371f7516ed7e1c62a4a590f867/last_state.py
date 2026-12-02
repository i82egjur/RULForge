import torch
from rulforge.components.generic.projectors.base import BaseProjector


class LastState(BaseProjector):
    """Select the last recurrent layer's terminal state.

    Bidirectional selection concatenates forward and backward terminal states
    in that order. Masked LSTM states have already been restored to batch
    order and cleared for empty rows.
    """

    input_kind = ("lstm_state", "gru_state", "masked_lstm_state")
    _preserves_width = True
    output_kind = "vector"

    def __init__(self, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional

    @staticmethod
    def select(hidden, bidirectional):
        """Select from a (layers * directions, batch, hidden) state tensor."""
        if bidirectional:
            return torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return hidden[-1]

    def forward(self, encoded):
        state = encoded[1]
        hidden = state[0] if isinstance(state, tuple) else state
        return self.select(hidden, self.bidirectional)

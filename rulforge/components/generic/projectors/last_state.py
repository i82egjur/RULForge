import torch
from rulforge.components.generic.projectors.base import BaseProjector


class LastState(BaseProjector):
    """Select the last recurrent layer's terminal state.

    Bidirectional selection concatenates forward and backward terminal states
    in that order. Masked LSTM states have already been restored to batch
    order and cleared for empty rows.

    Parameters
    ----------
    bidirectional : bool
        Concatenate the forward and backward terminal states when true.
    """

    input_kind = ("lstm_state", "gru_state", "masked_lstm_state")
    _preserves_width = True
    output_kind = "vector"

    def __init__(self, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional

    @staticmethod
    def select(hidden, bidirectional):
        """Select from a (layers * directions, batch, hidden) state tensor.

        Parameters
        ----------
        hidden : torch.Tensor
            Stacked state tensor of shape (layers * directions, batch, hidden).
        bidirectional : bool
            Combine both directions of the final layer when true.

        Returns
        -------
        torch.Tensor
            Tensor of shape (batch, directions * hidden).
        """
        if bidirectional:
            return torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return hidden[-1]

    def forward(self, encoded):
        """Transform the encoded representation.

        Parameters
        ----------
        encoded : tuple
            Recurrent result containing the sequence and stacked hidden states.

        Returns
        -------
        torch.Tensor
            Final recurrent state of shape (batch, directions * hidden).
        """
        state = encoded[1]
        hidden = state[0] if isinstance(state, tuple) else state
        return self.select(hidden, self.bidirectional)

"""Recurrent sequence encoder with a Flipout weight posterior."""

import torch
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.direct_regression.variational.recurrent.bayesian_lstm_cell import BayesianLSTMCell


class FlipoutLSTMEncoder(BaseEncoder):

    """Run a Flipout LSTM across all time steps.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``32``.
    flipout : mapping or None
        Options forwarded to the Flipout affine layers. Default is ``None``.
    """

    output_kind = 'sampled_sequence'
    def __init__(self, input_dim, hidden_dim=32, *, flipout=None):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.hidden_dim = hidden_dim
        self.output_size = hidden_dim
        self.cell = BayesianLSTMCell(input_dim, hidden_dim, **(flipout or {}))

    def forward(self, x, sample=True):
        """Unroll the Flipout cell over the input sequence.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        torch.Tensor
            Hidden state sequence of shape (batch, time, hidden).
        """
        batch_size, seq_len, _ = x.size()

        h = x.new_zeros(batch_size, self.hidden_dim)
        c = x.new_zeros(batch_size, self.hidden_dim)

        outputs = []

        for t in range(seq_len):
            h, c = self.cell(
                x[:, t, :], (h, c), sample
            )
            outputs.append(h.unsqueeze(1))

        return torch.cat(outputs, dim=1)

    def kl_loss(self):
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        return self.cell.kl_loss()

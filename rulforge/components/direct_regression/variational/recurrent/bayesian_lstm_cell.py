import torch
import torch.nn as nn
from rulforge.components.direct_regression.variational.linear_flipout import LinearFlipout


class BayesianLSTMCell(nn.Module):
    """LSTM cell with Flipout affine transforms for the four gates.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    **flipout : keyword arguments
        Set the positive Gaussian prior standard deviation with ``prior_std``
        and the initial unconstrained posterior scale with ``initial_rho``.
        Both the input and recurrent affine transforms use these options.
    """

    def __init__(self, input_dim, hidden_dim, **flipout):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.hidden_dim = hidden_dim

        self.input_linear = LinearFlipout(
            input_dim, 4 * hidden_dim, **flipout
        )

        self.hidden_linear = LinearFlipout(
            hidden_dim, 4 * hidden_dim, **flipout
        )

    def forward(self, x, state, sample=True):
        """Advance the recurrent hidden and cell states by one time step.

        Parameters
        ----------
        x : torch.Tensor
            Current floating input of shape (batch, input_dim).
        state : tuple of torch.Tensor
            Current hidden and cell states, each of shape (batch, hidden_dim).
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        tuple of torch.Tensor
            Next hidden and cell states, each (batch, hidden).
        """
        h, c = state

        gates = (
            self.input_linear(x, sample)
            + self.hidden_linear(h, sample)
        )

        i, f, g, o = gates.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return h, c

    def kl_loss(self):
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        return (
            self.input_linear.kl_loss()
            + self.hidden_linear.kl_loss()
        )

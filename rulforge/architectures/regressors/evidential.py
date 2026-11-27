"""NIG parameterization used in evidential SRGAN."""
import torch
from torch import nn
from torch.nn import functional as F


class EvidentialHead(nn.Linear):
    """Parameterize Normal–Inverse-Gamma predictions with an affine readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """
    def __init__(self, input_dim):
        """See the class documentation for initialization parameters."""
        super().__init__(input_dim, 4)

    def forward(self, x):
        """Transform unconstrained outputs into the four NIG parameters.

        Parameters
        ----------
        x : torch.Tensor
            Floating features of shape (batch, input_dim).

        Returns
        -------
        tuple of torch.Tensor
            Gamma, nu, alpha and beta, each (batch, 1). Gamma is in (0, 1), nu and
            beta are positive, and alpha exceeds one.
        """
        raw = super().forward(x)
        gamma = torch.sigmoid(raw[:, 0:1])
        nu = F.softplus(raw[:, 1:2]) + 1e-6
        alpha = F.softplus(raw[:, 2:3]) + 1.0 + 1e-6
        beta = F.softplus(raw[:, 3:4]) + 1e-6
        return gamma, nu, alpha, beta


class SigmoidColumnHead(nn.Linear):
    """Apply a sigmoid to a scalar affine readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """
    def __init__(self, input_dim):
        """See the class documentation for initialization parameters."""
        super().__init__(input_dim, 1)

    def forward(self, x):
        """Bound the linear point estimate to the normalized RUL scale.

        Parameters
        ----------
        x : torch.Tensor
            Floating features of shape (batch, input_dim).

        Returns
        -------
        torch.Tensor
            Point prediction of shape (batch, 1) after a sigmoid.
        """
        return torch.sigmoid(super().forward(x))

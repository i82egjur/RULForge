"""NIG parameterization used in evidential SRGAN."""
import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.generic.regressors.base import BaseRegressor


class EvidentialHead(nn.Linear, BaseRegressor):
    """Parameterize Normal–Inverse-Gamma predictions with an affine readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """

    input_kind = 'vector'
    prediction_kind = 'evidential'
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

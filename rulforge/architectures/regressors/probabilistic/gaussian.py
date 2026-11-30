"""Gaussian outputs and moment propagation through a regression head."""

from torch import nn

from rulforge.architectures.components.distributions import projected_diagonal_variance
from ..base import BaseRegressor


class GaussianRegressionHead(BaseRegressor):
    """Map latent location and diffusion to Gaussian RUL moments.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """

    input_kind = 'diffusion'
    prediction_kind = 'normal'
    def __init__(self, input_dim):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def location(self, mu):
        """Project the latent Gaussian location to point RUL.

        Parameters
        ----------
        mu : torch.Tensor
            Floating Gaussian location tensor.

        Returns
        -------
        torch.Tensor
            RUL location with the final latent axis removed.
        """
        return self.linear(mu).squeeze(-1)

    def projected_diffusion(self, scale):
        """Project independent diffusion into the RUL variance rate.

        Parameters
        ----------
        scale : float
            Multiplicative factor converting normalized RUL values to their
            original units.

        Returns
        -------
        torch.Tensor
            Variance per unit time with the final latent axis removed.
        """
        return projected_diagonal_variance(scale, self.linear.weight.squeeze(0))

    def forward(self, mu, sigma):
        """Propagate diagonal Gaussian moments through the scalar affine readout.

        Parameters
        ----------
        mu : torch.Tensor
            Floating Gaussian location tensor.
        sigma : torch.Tensor
            Positive Gaussian standard deviation tensor, aligned with the location.

        Returns
        -------
        tuple of torch.Tensor
            Location and standard deviation, with the final latent axis removed.
        """
        variance = self.projected_diffusion(sigma)
        return self.location(mu), variance.clamp_min(1e-8).sqrt()

from .affine_moments import AffineMomentHead, RegressorHead
from .positive_gaussian import PositiveGaussianHead

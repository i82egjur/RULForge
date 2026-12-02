"""Distributional losses for within-trajectory temporal displacement."""
import math

import torch
from torch import nn

from rulforge.components.distributions import projected_diagonal_variance
from rulforge.components.generic.losses.crps import gaussian_crps
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.generic.losses.base import BaseLoss


class TemporalDisplacementCRPSLoss(BaseLoss):
    """Projected displacement with a horizon-scaled diffusion variance.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    eps : float
        Numerical stabilization constant as used by this operation. Default is
        ``1e-08``.
    lambda_reg : float
        Weight on one half of the displacement variance. Default is ``5.0``.
    """
    def __init__(self, latent_dim, eps=1e-8, lambda_reg=5.0):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.projection_a = nn.Parameter(torch.ones(latent_dim) / math.sqrt(latent_dim))
        self.eps = eps
        self.lambda_reg = lambda_reg

    def forward(self, mu, beta, i, j, delta_t):
        r"""Score Gaussian latent displacement against observed temporal gaps.

        Parameters
        ----------
        mu : torch.Tensor
            Latent locations of shape (batch, latent).
        beta : torch.Tensor
            Diffusion coefficients of shape (batch, latent). Squared coefficients
            scale variance per unit time.
        i : torch.LongTensor
            Source indices of shape (pairs,).
        j : torch.LongTensor
            Destination indices of shape (pairs,).
        delta_t : torch.Tensor
            Time gaps of shape (pairs,), clamped at zero.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        The learned projection a is normalized. The projected variance is floored to get the effective variance. An empty set gives differentiable zero.

        .. math::

            m_{ij}=a^\top(\mu_j-\mu_i),\quad v_{ij}=\Delta t\sum_d a_d^2\beta_{id}^2,\quad L=E[\operatorname{CRPS}(\mathcal N(m_{ij},\text{variance}=v^*_{ij}),\Delta t)+\tfrac12\lambda v^*_{ij}].
        """
        if (mu.dim() != 2 or mu.shape != beta.shape or mu.size(1) != self.projection_a.numel()
                or i.dim() != 1 or i.shape != j.shape or i.shape != delta_t.shape):
            raise ValueError("Expected matching [batch, latent] tensors and vector pair indices and gaps")
        if i.numel() == 0:
            return mu.sum() * 0.0
        delta_t = delta_t.detach().clamp_min(0.0)
        a = self.projection_a / self.projection_a.norm().clamp_min(self.eps)
        mean_proj = ((mu[j] - mu[i]) * a).sum(dim=-1)
        var_proj = projected_diagonal_variance(beta[i], a) * delta_t
        std_proj = var_proj.clamp_min(self.eps).sqrt()
        score = gaussian_crps(mean_proj, std_proj, delta_t, reduction="none")
        return add_weighted_terms(score, (0.5 * self.lambda_reg, std_proj.pow(2))).mean()

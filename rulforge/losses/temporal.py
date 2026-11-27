"""Distributional losses for within-trajectory temporal displacement."""
import math

import torch
from torch import nn

from .probabilistic import empirical_crps, gaussian_crps



def temporal_pairwise_loss(z1, z2, y, fair=False):
    r"""Score the summed signed displacement of latent samples against time gaps.

    Parameters
    ----------
    z1 : torch.Tensor
        Earlier latent draws of shape (draws, batch, latent).
    z2 : torch.Tensor
        Later latent draws matching z1.
    y : torch.Tensor
        One signed time gap per pair.
    fair : bool
        Use the finite-ensemble correction, which requires at least two draws.
        Default is ``False``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\operatorname{CRPS}(\{\sum_d(z_{2,sd}-z_{1,sd})\}_{s=1}^S,\Delta t).
    """
    if z1.dim() != 3 or z1.shape != z2.shape:
        raise ValueError("Latent samples must have matching [samples, batch, dimensions] shapes")
    target = y.reshape(-1).to(device=z1.device, dtype=z1.dtype)
    if target.numel() != z1.shape[1]:
        raise ValueError("Expected one target displacement per pair")
    return empirical_crps((z2 - z1).sum(dim=-1), target, fair=fair)


class TemporalDisplacementCRPSLoss(nn.Module):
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

            m_{ij}=a^\top(\mu_j-\mu_i),\quad v_{ij}=\Delta t\sum_d a_d^2\beta_{id}^2,\quad L=E[\operatorname{CRPS}(\mathcal N(m_{ij},v^*_{ij}),\Delta t)+\tfrac12\lambda v^*_{ij}].
        """
        if (mu.dim() != 2 or mu.shape != beta.shape or mu.size(1) != self.projection_a.numel()
                or i.dim() != 1 or i.shape != j.shape or i.shape != delta_t.shape):
            raise ValueError("Expected matching [batch, latent] tensors and vector pair indices and gaps")
        if i.numel() == 0:
            return mu.sum() * 0.0
        delta_t = delta_t.detach().clamp_min(0.0)
        a = self.projection_a / self.projection_a.norm().clamp_min(self.eps)
        mean_proj = ((mu[j] - mu[i]) * a).sum(dim=-1)
        var_proj = (beta[i].pow(2) * a.pow(2)).sum(dim=-1) * delta_t
        std_proj = var_proj.clamp_min(self.eps).sqrt()
        return (gaussian_crps(mean_proj, std_proj, delta_t, reduction="none")
                + 0.5 * self.lambda_reg * std_proj.pow(2)).mean()

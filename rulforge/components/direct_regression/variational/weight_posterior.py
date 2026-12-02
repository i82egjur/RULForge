import math
import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.generic.losses.gaussian import gaussian_kl
from rulforge.components.direct_regression.losses.posterior import radial_gaussian_kl


class WeightPosterior(nn.Module):
    """One mean-field Gaussian or tensor-wise radial posterior event.

    Parameters
    ----------
    location : torch.Tensor
        Initial mean, with the shape of one weight or bias tensor.
    initial_scale : float
        Initial positive coordinate scale. Softplus of the learned
        unconstrained rho recovers the scale.
    radial : bool, optional
        Draw a scalar standard normal radius and a uniform direction over
        the event. Marginal variance is scale squared divided by event size.

    References
    ----------
    Farquhar, Osborne and Gal (2020). https://arxiv.org/abs/1907.00865
    """
    def __init__(self, location, initial_scale, radial=False):
        super().__init__()
        if not 0 < initial_scale < float("inf"):
            raise ValueError("Initial posterior scale must be positive and finite")
        self.location = nn.Parameter(location.detach().clone())
        rho = initial_scale + math.log(-math.expm1(-initial_scale))
        self.rho = nn.Parameter(torch.full_like(location, rho))
        self.radial = radial

    @property
    def scale(self):
        """Return the positive coordinate scale."""
        return F.softplus(self.rho).clamp_min(1e-20)

    @property
    def variance(self):
        """Return the marginal variance of each weight coordinate."""
        return self.scale.pow(2) / (self.location.numel() if self.radial else 1)

    def rsample(self, samples=None):
        """Draw a differentiable event or independently draw a leading sample axis.

        Parameters
        ----------
        samples : int or None
            Number of draws in the leading axis. None returns one event without that axis.

        Returns
        -------
        torch.Tensor
            Differentiable weight draws with trailing dimensions matching the location.
        """
        if samples is not None and (type(samples) is not int or samples < 1):
            raise ValueError("Posterior sample count must be a positive integer")
        shape = self.location.shape if samples is None else (samples,) + tuple(self.location.shape)
        noise = self.location.new_empty(shape).normal_()
        if self.radial:
            rows = noise.reshape(-1, self.location.numel())
            radius = rows.new_empty((rows.size(0), 1)).normal_()
            noise = (rows / rows.norm(2, dim=1, keepdim=True).clamp_min(1e-20) * radius).view(shape)
        return self.location + self.scale * noise

    def kl(self, prior_loc, prior_scale, radial_estimator="analytic"):
        """Calculate the event KL to an independent Gaussian prior.

        Parameters
        ----------
        prior_loc : float or torch.Tensor
            Mean of the independent Gaussian prior.
        prior_scale : float or torch.Tensor
            Positive standard deviation of the independent Gaussian prior.
        radial_estimator : str
            Use ``analytic`` or ``monte_carlo`` for the KL of a radial posterior.

        Returns
        -------
        torch.Tensor
            Scalar divergence summed over the weight event.
        """
        if not self.radial:
            return gaussian_kl(self.location, self.scale, prior_loc, prior_scale).sum()
        if radial_estimator not in ("analytic", "monte_carlo"):
            raise ValueError("Unknown radial KL estimator " + radial_estimator)
        draw = self.rsample() if radial_estimator == "monte_carlo" else None
        return radial_gaussian_kl(self.location, self.scale, prior_loc, prior_scale, draw)

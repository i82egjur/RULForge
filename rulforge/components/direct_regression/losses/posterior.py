import math

from torch.nn import functional as F

from rulforge.components.generic.losses.gaussian import gaussian_kl
from rulforge.components.generic.losses.nll import normal_nll_elements


def flipout_kl(mean, rho, prior_std):
    r"""Sum the KL from Flipout weights to their zero-centered Gaussian prior.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    rho : torch.Tensor
        Unconstrained scale parameter mapped through softplus.
    prior_std : float or torch.Tensor
        Positive standard deviation of the zero-centered weight prior.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\sum_i D_{\mathrm{KL}}(\mathcal N(\mu_i,\operatorname{softplus}(\rho_i)^2)\Vert\mathcal N(0,\sigma_p^2)).
    """
    return gaussian_kl(mean, F.softplus(rho), 0.0, prior_std).sum()


def radial_gaussian_kl(location, scale, prior_loc, prior_scale, draw=None):
    """Compute KL from a radial event to a factorized Gaussian prior.

    Parameters
    ----------
    location, scale : torch.Tensor
        Aligned location and positive coordinate scales, with all axes forming
        a single event of size D.
    prior_loc, prior_scale : float
        Scalar Gaussian prior location and positive standard deviation.
    draw : torch.Tensor or None, optional
        Reparameterized radial event to estimate the prior cross-entropy.
        None integrates the cross-entropy analytically.

    Returns
    -------
    torch.Tensor
        Scalar KL, using exact radial entropy in both cases.

    Notes
    -----
    The whitened radius is half-normal and direction is uniform on the unit
    sphere. The polar Jacobian supplies a sphere area factor and radius
    raised to D - 1. The diagonal affine Jacobian supplies the product of
    scales. The marginal variance is scale squared divided by D.

    References
    ----------
    Farquhar, Osborne and Gal (2020). https://arxiv.org/abs/1907.00865
    """
    size = location.numel()
    log_sphere = math.log(2.) + size / 2. * math.log(math.pi) - math.lgamma(size / 2.)
    expected_log_radius = -(0.5772156649015329 + math.log(2.)) / 2.
    log_q = (0.5 * math.log(2. / math.pi) - 0.5 - log_sphere
             - (size - 1) * expected_log_radius - scale.log().sum())
    if draw is None:
        squared = ((location - prior_loc) / prior_scale).pow(2)
        squared = squared + (scale / prior_scale).pow(2) / size
        cross_entropy = 0.5 * squared.sum() + size * (math.log(prior_scale) + 0.5 * math.log(2. * math.pi))
    else:
        cross_entropy = normal_nll_elements(prior_loc, prior_scale, draw, math.log).sum()
    return log_q + cross_entropy

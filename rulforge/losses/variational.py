"""Gaussian regularizers and variational objectives."""
import math

import torch
from torch.nn import functional as F

from .probabilistic import gaussian_nll, normal_nll_elements
from .regression import matching


def standard_kl_logvar(mean, logvar, dim=1):
    r"""Compute diagonal Gaussian KL to a standard normal from log variances.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    logvar : torch.Tensor
        Natural log of Gaussian variance, elementwise aligned with mean.
    dim : int
        Axis holding the latent coordinates. Default is ``1``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\tfrac12 E_b\sum_d(\mu_d^2+\exp(v_d)-v_d-1).
    """
    matching(mean, logvar)
    if mean.dim() < 2:
        raise ValueError("Expected a batch and a latent axis")
    return -0.5 * (1.0 + logvar - mean.pow(2) - logvar.exp()).sum(dim=dim).mean()


def standard_kl_scale(mean, std):
    r"""Compute diagonal Gaussian KL to a standard normal from standard
    deviations.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    std : torch.Tensor
        Positive Gaussian standard deviations, elementwise aligned with mean.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\tfrac12 E_b\sum_d(\mu_d^2+\sigma_d^2-2\log\sigma_d-1).
    """
    matching(mean, std)
    return (0.5 * (mean.pow(2) + std.pow(2) - 2.0 * torch.log(std) - 1.0)).sum(dim=-1).mean()


def sampled_kl(samples, epsilon=1e-6):
    r"""Estimate diagonal Gaussian KL using empirical latent moments.

    Parameters
    ----------
    samples : torch.Tensor
        Floating latent draws of shape (draws, batch, latent).
    epsilon : float
        Numerical stabilization constant as used by this operation. Default is
        ``1e-06``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    Variance is estimated with the population variance across draws, plus epsilon.

    .. math::

        L=\tfrac12 E_b\sum_d(\hat\mu_d^2+v_d-\log v_d-1).
    """
    if samples.dim() != 3 or not samples.numel():
        raise ValueError("Expected nonempty [draws, batch, latent] samples")
    mean = samples.mean(dim=0)
    var = samples.var(dim=0, unbiased=False) + epsilon
    return (0.5 * (mean.pow(2) + var - var.log() - 1.0)).sum(dim=-1).mean()


def gaussian_kl(mean, std, prior_mean, prior_std):
    r"""Compute the elementwise KL from a Gaussian posterior to a Gaussian prior.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    std : torch.Tensor
        Positive Gaussian standard deviations, elementwise aligned with mean.
    prior_mean : float or torch.Tensor
        Location of the comparison Gaussian.
    prior_std : float or torch.Tensor
        Positive standard deviation of the zero-centered weight prior.

    Returns
    -------
    torch.Tensor
        Elementwise KL divergence in nats, broadcast to the posterior shape.

    Notes
    -----
    .. math::

        D_{\rm KL}(q\Vert p)=\log(\sigma_p/\sigma_q)+\frac{\sigma_q^2+(\mu_q-\mu_p)^2}{2\sigma_p^2}-\tfrac12.
    """
    return (torch.log(prior_std / std) +
            (std.pow(2) + (mean - prior_mean).pow(2)) / (2.0 * prior_std ** 2) - 0.5)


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


def variational_mse(prediction, target, mean, logvar, kl_weight=1.0):
    r"""Combine mean squared error and a diagonal latent KL penalty.

    Parameters
    ----------
    prediction : torch.Tensor
        Floating forecasts with the same shape and units as target.
    target : torch.Tensor
        Floating targets with one value per forecast.
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    logvar : torch.Tensor
        Natural log of Gaussian variance, elementwise aligned with mean.
    kl_weight : float
        Coefficient multiplying the KL divergence. Default is ``1.0``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\operatorname{MSE}(\hat y,y)+\lambda D_{\rm KL}(q\Vert\mathcal N(0,I)).
    """
    matching(prediction, target)
    return F.mse_loss(prediction, target) + kl_weight * standard_kl_logvar(mean, logvar)


def bayesian_gaussian(mean, std, target, kl, kl_weight=1e-6, reduction="mean"):
    r"""Combine Gaussian NLL and a weighted Bayesian parameter KL.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    std : torch.Tensor
        Positive Gaussian standard deviations, elementwise aligned with mean.
    target : torch.Tensor
        Floating targets with one value per forecast.
    kl : torch.Tensor
        Scalar KL divergence in nats.
    kl_weight : float
        Coefficient multiplying the KL divergence. Default is ``1e-06``.
    reduction : {'mean', 'sum', 'none'}
        Reduce over all elements or keep the elementwise result. Default is
        ``'mean'``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\operatorname{NLL}(y;\mu,\sigma)+\lambda D_{\rm KL}(q\Vert p).
    """
    return gaussian_nll(mean, std, target, reduction=reduction) + kl_weight * kl


def sequential_elbo(output, target, kl_weight=1.0):
    r"""Compute the negative sequential ELBO for a Gaussian observation model.

    Parameters
    ----------
    output : mapping
        Observation mu and std of shape (batch, time, features), and mu_q,
        std_q, mu_p and std_p of shape (batch, time, latent).
    target : torch.Tensor
        Observation target of shape (batch, time, features) or (batch, time)
        for scalar observations. An included output target takes precedence.
    kl_weight : float
        Coefficient multiplying the KL divergence. Default is ``1.0``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=E_{b,t}[-\log p(y_{bt}\mid z_{bt})+\lambda D_{\rm KL}(q_{bt}\Vert p_{bt})].
    """
    target = output.get("target", target)
    if target.dim() == 2:
        target = target.unsqueeze(-1)
    mean, std = output["mu"], output["std"]
    matching(mean, std, target)
    nll = normal_nll_elements(mean, std, target, torch.log).sum(dim=-1).mean()
    moments = [output[name] for name in ("mu_q", "std_q", "mu_p", "std_p")]
    matching(*moments)
    kl = gaussian_kl(*moments).sum(dim=-1).mean()
    return nll + kl_weight * kl


def pooling_kl(log_prior, score, reduction="batchmean"):
    r"""Compute the pooling KL with a log-space prior input.

    Parameters
    ----------
    log_prior : torch.Tensor
        Log prior probabilities with the same shape as score.
    score : torch.Tensor
        Pooling probabilities aligned elementwise with the log prior.
    reduction : str
        Torch KL reduction, typically 'batchmean' for total divergence divided
        by batch size. Default is ``'batchmean'``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\operatorname{reduce}[q_i(\log q_i-\log p_i)].
    """
    matching(log_prior, score)
    return F.kl_div(log_prior, score, reduction=reduction)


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
    else:
        squared = ((draw - prior_loc) / prior_scale).pow(2)
    cross_entropy = 0.5 * squared.sum() + size * (math.log(prior_scale) + 0.5 * math.log(2. * math.pi))
    return log_q + cross_entropy


def negative_weight_elbo(mean_nll, kl, dataset_size, input_elements=1):
    """Scale minibatch mean NLL and a global weight KL once.

    Parameters
    ----------
    mean_nll : torch.Tensor
        Gaussian NLL averaged over observations and stochastic passes.
    kl : torch.Tensor
        Global KL summed over all weight and bias events.
    dataset_size : int
        Number of observations in the training objective's data plate.
    input_elements : int, optional
        Common divisor. The BayesRUL configuration uses window length times
        number of features. The conventional per-observation ELBO uses one.

    Returns
    -------
    torch.Tensor
        Negative ELBO equal to (mean_nll + kl / dataset_size) / input_elements.
    """
    if dataset_size < 1 or input_elements < 1:
        raise ValueError("ELBO requires positive dataset size and input element count")
    return (mean_nll + kl / dataset_size) / input_elements

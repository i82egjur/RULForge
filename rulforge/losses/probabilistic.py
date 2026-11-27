"""Differentiable scores for Gaussian and sampled predictions."""
import math

import torch
from torch import nn

from .regression import matching, reduce


def normal_nll_elements(mean, std, target, log):
    r"""Evaluate the Gaussian negative log density elementwise.

    Parameters
    ----------
    mean : array-like
        Gaussian location, broadcast-compatible with std and target.
    std : array-like
        Positive standard deviation, in the same units as mean.
    target : array-like
        Observed value, in the same units as mean.
    log : callable
        Elementwise logarithm for the input array backend.

    Returns
    -------
    array-like
        Negative log densities with the broadcast shape of the inputs.

    Notes
    -----
    .. math::

        \ell=\log\sigma+\tfrac12((y-\mu)/\sigma)^2+\tfrac12\log(2\pi).
    """
    return log(std) + 0.5 * ((target - mean) / std) ** 2 + 0.5 * math.log(2.0 * math.pi)


def normal_absolute_terms(z, cdf, exp):
    r"""Evaluate the signed Gaussian CDF and twice the standard normal density.

    Parameters
    ----------
    z : torch.Tensor
        Floating-point latent values.
    cdf : array-like
        Standard normal CDF evaluated at z.
    exp : callable
        Elementwise exponential for the input array backend.

    Returns
    -------
    tuple
        Elementwise signed CDF and twice the Gaussian density.

    Notes
    -----
    .. math::

        (2\Phi(z)-1,\;2\phi(z)).
    """
    return 2.0 * cdf - 1.0, 2.0 * (exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi))


def _normal_inputs(mean, std, target):
    if mean.numel() != target.numel():
        raise ValueError("Expected one Gaussian mean and scale per target")
    matching(mean, std)
    return target.reshape_as(mean)


def gaussian_nll(mean, std, target, reduction="mean", min_scale=0., full=True):
    r"""Compute the Gaussian negative log likelihood.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    std : torch.Tensor
        Positive Gaussian standard deviations, elementwise aligned with mean.
    target : torch.Tensor
        Floating targets with one value per forecast.
    reduction : {'mean', 'sum', 'none'}
        Reduce over all elements or keep the elementwise result. Default is
        ``'mean'``.

    min_scale : float, optional
        Optional floor with identity gradient, matching the clamped Gaussian
        variance loss when set to the square root of its variance floor.
    full : bool, optional
        Include the Gaussian normalization constant.

    Returns
    -------
    torch.Tensor
        Scalar reduced objective or a tensor matching mean under
        reduction='none'.

    Raises
    ------
    ValueError
        Gaussian means and scales have different shapes or the target count differs.

    Notes
    -----
    .. math::

        \ell=\log\sigma+\tfrac12((y-\mu)/\sigma)^2+\tfrac12\log(2\pi).
    """
    target = _normal_inputs(mean, std, target)
    if min_scale:
        # Clamp variance with identity gradient, as in PyTorch's Gaussian NLL.
        variance = std.pow(2)
        safe = variance + (variance.clamp_min(min_scale ** 2) - variance).detach()
        result = 0.5 * (safe.log() + (target - mean).pow(2) / safe)
        if full:
            result = result + 0.5 * math.log(2. * math.pi)
    else:
        result = normal_nll_elements(mean, std, target, torch.log)
        if not full:
            result = result - 0.5 * math.log(2. * math.pi)
    return reduce(result, reduction)


def gaussian_crps(mean, std, target, reduction="mean", min_scale=0.0):
    r"""Compute the closed-form Gaussian CRPS.

    Parameters
    ----------
    mean : torch.Tensor
        Floating Gaussian means with the same shape as their scales.
    std : torch.Tensor
        Positive Gaussian standard deviations, elementwise aligned with mean.
    target : torch.Tensor
        Floating targets with one value per forecast.
    reduction : {'mean', 'sum', 'none'}
        Reduce over all elements or keep the elementwise result. Default is
        ``'mean'``.
    min_scale : float
        Optional lower bound for standard deviations. Zero leaves scales
        unchanged. Default is ``0.0``.

    Returns
    -------
    torch.Tensor
        Scalar reduced score or a tensor matching mean under reduction='none',
        in target units.

    Raises
    ------
    ValueError
        Gaussian means and scales have different shapes or the target count differs.

    Notes
    -----
    .. math::

        \operatorname{CRPS}=\sigma[z(2\Phi(z)-1)+2\phi(z)-1/\sqrt{\pi}],\quad z=(y-\mu)/\sigma.
    """
    target = _normal_inputs(mean, std, target)
    if min_scale:
        std = std.clamp_min(min_scale)
    residual = (target - mean) / std
    cdf = 0.5 * (1.0 + torch.erf(residual / math.sqrt(2.0)))
    signed_cdf, density = normal_absolute_terms(residual, cdf, torch.exp)
    return reduce(std * (residual * signed_cdf + density - 1.0 / math.sqrt(math.pi)), reduction)


def _check_draws(samples, target):
    if (samples.dim() != 2 or target.dim() != 1 or samples.size(1) != target.numel()
            or not samples.numel()):
        raise ValueError("Expected nonempty [draws, batch] samples and [batch] targets")


class SampledRMSELoss(nn.Module):
    """Average the batch RMSE over predictive draws.

    Parameters
    ----------
    epsilon : float
        Numerical stabilization constant as used by this operation. Default is
        ``1e-08``.
    """
    def __init__(self, epsilon=1e-8):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.epsilon = epsilon

    def forward(self, samples, target):
        r"""Calculate RMSE separately for each draw and average the scores.

        Parameters
        ----------
        samples : torch.Tensor
            Floating forecast draws of shape (draws, batch).
        target : torch.Tensor
            One floating target per observation, flattened to (batch,).

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\frac1S\sum_s\sqrt{\frac1B\sum_i(x_{si}-y_i)^2+\epsilon}.
        """
        target = target.reshape(-1)
        _check_draws(samples, target)
        return ((samples - target.view(1, -1)).pow(2).mean(dim=1) + self.epsilon).sqrt().mean()


def empirical_crps(samples, target, fair=False, reduction="mean"):
    r"""Score sample forecasts with the empirical continuous ranked probability
    score.

    Parameters
    ----------
    samples : torch.Tensor
        Floating forecast draws of shape (draws, batch).
    target : torch.Tensor
        Floating target vector of shape (batch,), in the same units as samples.
    fair : bool
        Use the finite-ensemble correction, which requires at least two draws.
        Default is ``False``.
    reduction : {'mean', 'sum', 'none'}
        Reduce over all elements or keep the elementwise result. Default is
        ``'mean'``.

    Returns
    -------
    torch.Tensor
        Scalar reduced score or a (batch,) score vector under reduction='none',
        in target units.

    Raises
    ------
    ValueError
        Forecast draws and targets are empty or misaligned, or fair CRPS
        has fewer than two draws.

    Notes
    -----
    The denominator d is S squared by default and S(S-1) for fair CRPS.

    .. math::

        \operatorname{CRPS}=\frac1S\sum_s|x_s-y|-\frac1{2d}\sum_{s,t}|x_s-x_t|.
    """
    _check_draws(samples, target)
    n = samples.size(0)
    if fair and n < 2:
        raise ValueError("fair CRPS requires at least two samples")
    ordered = torch.sort(samples, dim=0)[0]
    rank = torch.arange(1, n + 1, device=samples.device, dtype=samples.dtype).unsqueeze(1)
    denominator = n * (n - 1) if fair else n * n
    dispersion = ((2 * rank - n - 1) * ordered).sum(dim=0) / float(denominator)
    accuracy = (samples - target.unsqueeze(0)).abs().mean(dim=0)
    return reduce(accuracy - dispersion, reduction)


def rgcnu_mean_std(prediction, target, log_variance, mix):
    r"""Compute the optional RGCNU log-variance objective.

    Parameters
    ----------
    prediction : torch.Tensor
        Floating forecasts with the same shape and units as target.
    target : torch.Tensor
        Floating targets with one value per forecast.
    log_variance : torch.Tensor
        Natural logarithm of the variance.
    mix : float
        Relative weight on the dispersion penalty. The likelihood receives
        weight 1 - mix.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    Here m is mix and v is the supplied log variance.

    .. math::

        L=(1-m)E[\tfrac12(e^2\exp(-v)+v)]+m\sum_i\exp(2v_i).
    """
    matching(prediction, target, log_variance)
    residual = prediction - target
    likelihood = (0.5 * torch.exp(-log_variance) * residual.pow(2) + 0.5 * log_variance).mean()
    spread = torch.exp(2 * log_variance).sum()
    return (1 - mix) * likelihood + mix * spread

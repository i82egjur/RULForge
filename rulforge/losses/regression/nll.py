"""Negative log likelihood for Gaussian forecasts and Gaussian mixtures."""
import math

import torch

from ..base import BaseLoss
from .normal import normal_targets
from rulforge.core.distances import squared_difference


class NLLLoss:
    """Gaussian negative log density with explicit reduction and parameterization."""

    @staticmethod
    def normal_nll_elements(mean, std, target, log):
        r"""Evaluate Gaussian negative log density on broadcast-compatible inputs.

        The elementwise score is
        :math:`\log\sigma + ((y-\mu)/\sigma)^2/2 + \log(2\pi)/2`.
        Supply the logarithm from the input array backend.
        """
        return log(std) + 0.5 * squared_difference((target - mean) / std) + 0.5 * math.log(2.0 * math.pi)

    @staticmethod
    def gaussian_nll(mean, std, target, reduction="mean", min_scale=0., full=True):
        r"""Score aligned Gaussian means, positive standard deviations and targets.

        The target may be reshaped to match the mean. Use ``reduction="none"``
        for one score per forecast, or ``"mean"`` or ``"sum"`` for a scalar.
        ``min_scale`` floors the variance at its square while preserving the
        unclipped variance gradient. ``full=False`` omits :math:`\log(2\pi)/2`.
        """
        target = normal_targets(mean, std, target)
        if min_scale:
            # Clamp variance with identity gradient, as in PyTorch's Gaussian NLL.
            variance = std.pow(2)
            safe = variance + (variance.clamp_min(min_scale ** 2) - variance).detach()
            result = NLLLoss.normal_variance_elements(mean, safe, target, torch.log, full=full)
        else:
            result = NLLLoss.normal_nll_elements(mean, std, target, torch.log)
            if not full:
                result = result - 0.5 * math.log(2. * math.pi)
        return BaseLoss.reduce(result, reduction)

    @staticmethod
    def normal_variance_elements(mean, variance, target, log, *, full=True):
        """Score a Gaussian parameterized by its variance; retain broadcast shape."""
        result = 0.5 * (log(variance) + squared_difference(target, mean) / variance)
        return result + 0.5 * math.log(2. * math.pi) if full else result

    @staticmethod
    def gaussian_mixture(loc, scale, target, log, logsumexp):
        """Return equally weighted Gaussian mixture NLL for each observation."""
        log_density = -NLLLoss.normal_nll_elements(loc, scale, target, log)
        return math.log(len(loc)) - logsumexp(log_density, 0)


normal_nll_elements = NLLLoss.normal_nll_elements
gaussian_nll = NLLLoss.gaussian_nll

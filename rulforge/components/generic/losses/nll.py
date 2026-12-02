"""Negative log likelihood for Gaussian forecasts and Gaussian mixtures."""
import math

import torch

from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.normal import normal_targets
from rulforge.core.distances import squared_difference


class NLLLoss:
    """Gaussian negative log density with explicit reduction and parameterization."""

    @staticmethod
    def normal_nll_elements(mean, std, target, log, *, full=True):
        r"""Evaluate Gaussian negative log density on broadcast-compatible inputs.

        The elementwise score is
        :math:`\log\sigma + ((y-\mu)/\sigma)^2/2 + \log(2\pi)/2`.
        Supply the logarithm from the input array backend. Set full=False
        to omit the normalizing constant.

        Parameters
        ----------
        mean : array-like
            Gaussian locations aligned with the targets.
        std : array-like
            Strictly positive Gaussian standard deviations.
        target : array-like
            Observed outcomes aligned with the forecast axis.
        log : callable
            Elementwise logarithm compatible with the input array backend.
        full : bool
            Include the Gaussian log normalizing constant when true.

        Returns
        -------
        array-like
            Scores in the broadcast shape and array backend of the inputs.
        """
        return NLLLoss._normal_score(log(std), squared_difference((target - mean) / std), full)

    @staticmethod
    def gaussian_nll(mean, std, target, reduction="mean", min_scale=0., full=True):
        r"""Score aligned Gaussian means, positive standard deviations and targets.

        The target may be reshaped to match the mean. Use ``reduction="none"``
        for one score per forecast, or ``"mean"`` or ``"sum"`` for a scalar.
        ``min_scale`` floors the variance at its square while preserving the
        unclipped variance gradient. ``full=False`` omits :math:`\log(2\pi)/2`.

        Parameters
        ----------
        mean : torch.Tensor
            Gaussian locations aligned with the targets.
        std : torch.Tensor
            Strictly positive Gaussian standard deviations.
        target : torch.Tensor
            Observed outcomes aligned with the Gaussian locations.
        reduction : str
            One of ``none``, ``mean`` or ``sum``.
        min_scale : float
            Optional positive floor for the effective standard deviation.
        full : bool
            Include the Gaussian log normalizing constant when true.

        Returns
        -------
        torch.Tensor
            One score per forecast if unreduced, or a scalar tensor after reduction.
        """
        target = normal_targets(mean, std, target)
        if min_scale:
            # Clamp variance with identity gradient, as in PyTorch's Gaussian NLL.
            variance = std.pow(2)
            safe = variance + (variance.clamp_min(min_scale ** 2) - variance).detach()
            result = NLLLoss.normal_variance_elements(mean, safe, target, torch.log, full=full)
        else:
            result = NLLLoss.normal_nll_elements(mean, std, target, torch.log, full=full)
        return BaseLoss.reduce(result, reduction)

    @staticmethod
    def normal_variance_elements(mean, variance, target, log, *, full=True):
        """Score a Gaussian parameterized by its variance; retain broadcast shape.

        Parameters
        ----------
        mean : array-like
            Gaussian locations aligned with the targets.
        variance : array-like
            Strictly positive Gaussian variances.
        target : array-like
            Observed outcomes aligned with the forecast axis.
        log : callable
            Elementwise logarithm compatible with the input array backend.
        full : bool
            Include the Gaussian log normalizing constant when true.

        Returns
        -------
        array-like
            Scores in the broadcast shape and array backend of the inputs.
        """
        return NLLLoss._normal_score(0.5 * log(variance), squared_difference(target, mean) / variance, full)

    @staticmethod
    def _normal_score(log_scale, squared_standardized_error, full):
        score = log_scale + 0.5 * squared_standardized_error
        return score + 0.5 * math.log(2. * math.pi) if full else score

    @staticmethod
    def gaussian_mixture(loc, scale, target, log, logsumexp):
        """Return equally weighted Gaussian mixture NLL for each observation.

        Parameters
        ----------
        loc : array-like
            Gaussian component locations of shape (components, observations).
        scale : array-like
            Positive component standard deviations matching the location array.
        target : array-like
            Observed outcomes aligned with the forecast axis.
        log : callable
            Elementwise logarithm compatible with the input array backend.
        logsumexp : callable
            Stable log-sum-exp along the component axis.

        Returns
        -------
        array-like
            One mixture score per observation.
        """
        log_density = -NLLLoss.normal_nll_elements(loc, scale, target, log)
        return math.log(len(loc)) - logsumexp(log_density, 0)


normal_nll_elements = NLLLoss.normal_nll_elements
gaussian_nll = NLLLoss.gaussian_nll

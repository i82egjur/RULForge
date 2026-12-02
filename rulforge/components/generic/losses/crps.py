"""Continuous ranked probability scores."""
import math

import numpy as np
import torch

from rulforge.core._numerics import trapezoid
from rulforge.core.distances import absolute_difference
from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.normal import normal_targets
from rulforge.components.generic.losses.squared_error import check_draws


class CRPSLoss:
    """Gaussian, empirical and evaluation-specific CRPS formulations."""

    @staticmethod
    def normal_absolute_terms(z, cdf, exp):
        r"""Return :math:`2\Phi(z)-1` and :math:`2\phi(z)` elementwise.

        Parameters
        ----------
        z : array-like
            Standardized residuals.
        cdf : array-like
            Standard normal CDF evaluated at z.
        exp : callable
            Elementwise exponential compatible with the input array backend.

        Returns
        -------
        tuple
            Two arrays containing signed CDF values and twice the normal density.
        """
        return 2.0 * cdf - 1.0, 2.0 * (exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi))

    @staticmethod
    def gaussian_crps(mean, std, target, reduction="mean", min_scale=0.0):
        r"""Score aligned Gaussian means, scales and one target per forecast.

        For :math:`z=(y-\mu)/\sigma`, the score is

        .. math::

            \sigma[z(2\Phi(z)-1)+2\phi(z)-1/\sqrt{\pi}].

        ``min_scale`` optionally floors positive scales. Use ``reduction="none"``
        for per-forecast scores in target units, or ``"mean"`` or ``"sum"``.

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

        Returns
        -------
        torch.Tensor
            One score per forecast if unreduced, or a scalar tensor after reduction.
        """
        target = normal_targets(mean, std, target)
        if min_scale:
            std = std.clamp_min(min_scale)
        cdf = lambda z: 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        return BaseLoss.reduce(CRPSLoss.normal(target - mean, std, cdf, torch.exp), reduction)

    @staticmethod
    def normal(delta, std, cdf, exp, *, limit=None):
        """Return broadcast Gaussian CRPS from a location residual and scale.

        Parameters
        ----------
        delta : array-like
            Difference between a location and an outcome or second location.
        std : array-like
            Strictly positive Gaussian standard deviations.
        cdf : callable
            Standard normal CDF for the input backend.
        exp : callable
            Elementwise exponential compatible with the input array backend.
        limit : float or None
            Optional absolute cap on the standardized residual in the CDF and density.

        Returns
        -------
        array-like
            Scores in the broadcast shape and array backend of the inputs.
        """
        return CRPSLoss._normal_score(delta, std, cdf, exp, limit, 1.0 / math.sqrt(math.pi))

    @staticmethod
    def normal_absolute(delta, std, cdf, exp, *, limit=None):
        """Return the expected absolute value of a Gaussian with location delta.

        Parameters
        ----------
        delta : array-like
            Difference between a location and an outcome or second location.
        std : array-like
            Strictly positive Gaussian standard deviations.
        cdf : callable
            Standard normal CDF for the input backend.
        exp : callable
            Elementwise exponential compatible with the input array backend.
        limit : float or None
            Optional absolute cap on the standardized residual in the CDF and density.

        Returns
        -------
        array-like
            Expected absolute value in the broadcast shape of the inputs.
        """
        return CRPSLoss._normal_score(delta, std, cdf, exp, limit, 0.0)

    @staticmethod
    def _normal_score(delta, std, cdf, exp, limit, correction):
        z = delta / std
        if limit is not None:
            z = z.clip(-limit, limit)
        signed_cdf, density = CRPSLoss.normal_absolute_terms(z, cdf(z), exp)
        if limit is None:
            return std * (z * signed_cdf + density - correction)
        # Keep delta in target units after clipping the CDF argument.
        absolute_moment = std * density + delta * signed_cdf
        return absolute_moment - std * correction if correction else absolute_moment

    @staticmethod
    def gaussian_mixture(target, loc, scale, absolute_moment, hypot):
        """Score an equally weighted Gaussian mixture via pairwise absolute moments.

        Parameters
        ----------
        target : array-like
            Observed outcomes aligned with the forecast axis.
        loc : array-like
            Gaussian component locations of shape (components, observations).
        scale : array-like
            Positive component standard deviations matching the location array.
        absolute_moment : callable
            Gaussian absolute moment from a residual and scale.
        hypot : callable
            Compute the combined scale of independent Gaussian variables.

        Returns
        -------
        array-like
            One mixture score per observation.
        """
        score = absolute_moment(loc - target, scale).mean(axis=0)
        for component, component_scale in zip(loc, scale):
            pair_moment = absolute_moment(component - loc, hypot(component_scale, scale))
            score -= pair_moment.mean(axis=0) / (2 * len(loc))
        return score

    @staticmethod
    def quantiles(target, levels, values):
        """Twice the trapezoidal integral of pinball loss at supplied levels.

        Parameters
        ----------
        target : array-like
            Observed outcomes aligned with the forecast axis.
        levels : numpy.ndarray
            Quantile probabilities in increasing order.
        values : numpy.ndarray
            Quantile predictions shaped (levels, observations).

        Returns
        -------
        float
            Approximate CRPS averaged across observations.
        """
        residual = target - values
        loss = np.maximum(levels[:, None] * residual, (levels[:, None] - 1) * residual)
        return 2 * trapezoid(loss, x=levels, axis=0).mean()

    @staticmethod
    def empirical_crps(samples, target, fair=False, reduction="mean"):
        r"""Score draws shaped (draws, batch) against a (batch,) target.

        .. math::

            \operatorname{CRPS}=S^{-1}\sum_s|x_s-y|-(2d)^{-1}\sum_{s,t}|x_s-x_t|.

        By default :math:`d=S^2`. With ``fair=True`` use :math:`d=S(S-1)`,
        which requires at least two draws. Use ``reduction="none"`` for one score
        per forecast, or ``"mean"`` or ``"sum"`` for a scalar.

        Parameters
        ----------
        samples : torch.Tensor
            Forecast draws shaped (draws, batch).
        target : torch.Tensor
            Observed scalar target for each batch item.
        fair : bool
            Use the finite-ensemble correction described above.
        reduction : str
            One of ``none``, ``mean`` or ``sum``.

        Returns
        -------
        torch.Tensor
            One score per forecast if unreduced, or a scalar tensor after reduction.
        """
        check_draws(samples, target)
        n = samples.size(0)
        if fair and n < 2:
            raise ValueError("fair CRPS requires at least two samples")
        ordered = torch.sort(samples, dim=0)[0]
        rank = torch.arange(1, n + 1, device=samples.device, dtype=samples.dtype).unsqueeze(1)
        denominator = n * (n - 1) if fair else n * n
        dispersion = ((2 * rank - n - 1) * ordered).sum(dim=0) / float(denominator)
        accuracy = absolute_difference(samples, target.unsqueeze(0)).mean(dim=0)
        return BaseLoss.reduce(accuracy - dispersion, reduction)



normal_absolute_terms = CRPSLoss.normal_absolute_terms
gaussian_crps = CRPSLoss.gaussian_crps
empirical_crps = CRPSLoss.empirical_crps

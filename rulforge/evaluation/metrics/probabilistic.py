"""Scoring rules and interval diagnostics for native predictive formats."""
import numpy as np
from rulforge.core.distances import absolute_difference
from scipy.special import logsumexp, ndtr
import torch

from rulforge.components.generic.inference.distributions import gaussian_moments as gaussian_moments
from rulforge.components.generic.inference.distributions import normal_cdf, prediction_interval
from rulforge.components.generic.losses.crps import CRPSLoss, empirical_crps
from rulforge.components.generic.losses.nll import NLLLoss, normal_nll_elements
from rulforge.components.generic.losses.squared_error import root_mean_square


def interval_coverage(target, lower, upper):
    """Return the fraction of observations within inclusive bounds."""
    return ((target >= lower) & (target <= upper)).mean()


class ProbabilisticMetrics:
    """Scoring rules and interval diagnostics for predictive distributions."""
    @staticmethod
    def crps(target, prediction):
        r"""Calculate CRPS for Gaussian, sample, quantile or mixture forecasts.

        Parameters
        ----------
        target : numpy.ndarray
            Floating target RUL vector of shape (observations,).
        prediction : dict
            Validated predictive distribution in the format accepted by
            Evaluator.evaluate.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        X and X prime are independent draws. Quantile CRPS uses trapezoidal integration of twice the pinball loss.

        .. math::

            E|X-y|-\tfrac12 E|X-X^\prime|.
        """
        kind = prediction["kind"]
        if kind == "samples":
            samples = prediction["samples"]
            return empirical_crps(torch.from_numpy(samples), torch.from_numpy(target)).item()
        if kind == "gaussian":
            with np.errstate(over="ignore"):
                return CRPSLoss.normal(prediction["mean"] - target, prediction["std"], ndtr, np.exp,
                                       limit=38.).mean()
        if kind == "quantiles":
            return CRPSLoss.quantiles(target, prediction["levels"], prediction["quantiles"])
        return CRPSLoss.gaussian_mixture(target, prediction["loc"], prediction["scale"],
                                         ProbabilisticMetrics.normal_absolute, np.hypot).mean()

    @staticmethod
    def nll(target, prediction):
        r"""Calculate Gaussian or equally weighted mixture negative log likelihood.

        Parameters
        ----------
        target : numpy.ndarray
            Floating target RUL vector of shape (observations,).
        prediction : dict
            Validated predictive distribution in the format accepted by
            Evaluator.evaluate.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            -E_i\log[\tfrac1K\sum_k\mathcal N(y_i;\mu_{ki},\sigma_{ki}^2)].
        """
        if prediction["kind"] == "gaussian":
            loc, scale = prediction["mean"], prediction["std"]
            return normal_nll_elements(loc, scale, target, np.log).mean()
        loc, scale = prediction["loc"], prediction["scale"]
        return NLLLoss.gaussian_mixture(loc, scale, target, np.log, logsumexp).mean()

    interval = staticmethod(prediction_interval)

    @staticmethod
    def picp(target, interval):
        r"""Find the fraction of targets inside their prediction intervals.

        Parameters
        ----------
        target : numpy.ndarray
            Floating target RUL vector of shape (observations,).
        interval : tuple of numpy.ndarray
            Inclusive lower and upper bounds, each of shape (observations,), in
            target units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[\mathbf 1\{\ell\le y\le u\}].
        """
        lower, upper = interval
        return interval_coverage(target, lower, upper)

    @staticmethod
    def mpiw(interval):
        r"""Calculate mean prediction interval width.

        Parameters
        ----------
        interval : tuple of numpy.ndarray
            Inclusive lower and upper bounds, each of shape (observations,), in
            target units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[u-\ell].
        """
        lower, upper = interval
        return np.mean(upper - lower)

    @staticmethod
    def nmpiw(target, interval):
        r"""Divide mean prediction interval width by the target range.

        Parameters
        ----------
        target : numpy.ndarray
            Floating target RUL vector of shape (observations,).
        interval : tuple of numpy.ndarray
            Inclusive lower and upper bounds, each of shape (observations,), in
            target units.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            E[u-\ell]/(\max y-\min y).
        """
        return ProbabilisticMetrics.mpiw(interval) / np.ptp(target)

    @staticmethod
    def reliability_score(target, interval, confidence):
        r"""Measure absolute calibration error at the requested interval coverage.

        Parameters
        ----------
        target : numpy.ndarray
            Floating target RUL vector of shape (observations,).
        interval : tuple of numpy.ndarray
            Inclusive lower and upper bounds, each of shape (observations,), in
            target units.
        confidence : float
            Central interval probability in (0, 1).

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        .. math::

            |\operatorname{PICP}-c|.
        """
        return absolute_difference(ProbabilisticMetrics.picp(target, interval), confidence)

    @staticmethod
    def min_predictive_std(prediction):
        r"""Find the smallest predictive standard deviation.

        Parameters
        ----------
        prediction : dict
            Validated predictive distribution in the format accepted by
            Evaluator.evaluate.

        Returns
        -------
        float
            Scalar metric value.

        Notes
        -----
        The formula is the mixture standard deviation. Samples use population standard deviation across draws.

        .. math::

            \min_i\sqrt{E_k[\sigma_{ki}^2]+\operatorname{Var}_k(\mu_{ki})}.
        """
        return ProbabilisticMetrics.predictive_std(prediction).min()

    @staticmethod
    def predictive_std(prediction):
        """Return one predictive standard deviation per observation."""
        kind = prediction["kind"]
        if kind == "gaussian":
            return prediction["std"]
        if kind == "samples":
            return prediction["samples"].std(axis=0)
        return gaussian_moments(prediction["loc"], prediction["scale"])["std"]

    @staticmethod
    def sharpness(prediction):
        """Compute the root mean predictive variance in target units."""
        return root_mean_square(ProbabilisticMetrics.predictive_std(prediction))

    @staticmethod
    def rmsce(target, prediction, calibration_bins, calibration_type):
        """Compute RMS error between nominal and observed interval coverages.

        Parameters
        ----------
        target : numpy.ndarray
            Observed scalar RULs.
        prediction : dict
            Gaussian or Gaussian mixture predictive distribution.
        calibration_bins : int
            Number of equally spaced nominal probabilities, including endpoints.
        calibration_type : {'interval', 'quantile'}
            Central-interval coverage or lower-tail PIT calibration.
        """
        if prediction["kind"] == "gaussian":
            pit = normal_cdf(target, prediction["mean"], prediction["std"])
        else:
            pit = normal_cdf(target, prediction["loc"], prediction["scale"], mixture=True)
        scores = np.sort(2 * np.abs(pit - 0.5) if calibration_type == "interval" else pit)
        nominal = np.linspace(0, 1, calibration_bins)
        observed = np.searchsorted(scores, nominal, side="right") / len(scores)
        return root_mean_square(observed - nominal)

    @staticmethod
    def bayesrul_nll(target, prediction):
        """Score a Gaussian using the reference variance floor and omitted constant."""
        mean, std = ((prediction["loc"][0], prediction["scale"][0])
                     if prediction["kind"] == "gaussian_mixture"
                     else (prediction["mean"], prediction["std"]))
        variance = np.maximum(std ** 2, 1e-6)
        return NLLLoss.normal_variance_elements(mean, variance, target, np.log, full=False).mean()

    @staticmethod
    def normal_absolute(delta, sigma):
        # Beyond 38 Gaussian standard deviations the correction is below float64 resolution.
        r"""Compute the expected absolute value of a Gaussian random variable.

        Parameters
        ----------
        delta : numpy.ndarray
            Gaussian location, usually prediction minus the observed target.
        sigma : numpy.ndarray
            Positive Gaussian standard deviations broadcast-compatible with delta.

        Returns
        -------
        numpy.ndarray
            Expected absolute values in the broadcast shape and units of delta and
            sigma.

        Notes
        -----
        .. math::

            E|X|=2\sigma\phi(z)+\delta[2\Phi(z)-1],\qquad z=\delta/\sigma.
        """
        with np.errstate(over="ignore"):
            return CRPSLoss.normal_absolute(delta, sigma, ndtr, np.exp, limit=38.)


normal_absolute = ProbabilisticMetrics.normal_absolute

"""Scoring rules and interval diagnostics for native predictive formats."""
import numpy as np
from scipy.special import logsumexp, ndtr, ndtri
import torch

from rulforge.losses.probabilistic import empirical_crps, normal_absolute_terms, normal_nll_elements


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
        z = np.clip(delta / sigma, -38., 38.)
    signed_cdf, density = normal_absolute_terms(z, ndtr(z), np.exp)
    return sigma * density + delta * signed_cdf


def gaussian_moments(loc, scale, variance="population"):
    """Compute moments of equally weighted conditional Gaussian predictions.

    Parameters
    ----------
    loc, scale : array-like
        Aligned arrays of shape (components, observations). Scale is the
        conditional standard deviation.
    variance : {'population', 'sample'}, optional
        Population gives the exact finite-mixture variance. Sample applies
        Bessel's correction to the epistemic term when there are two or more
        components.

    Returns
    -------
    dict
        Vectors of predictive mean, standard deviation, and aleatoric,
        epistemic and total variances. One component has zero epistemic variance.
    """
    loc, scale = np.asarray(loc, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    if (loc.ndim != 2 or loc.shape != scale.shape or not loc.size or
            not np.isfinite(loc).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Expected finite aligned Gaussian components with positive scales")
    if variance not in ("population", "sample"):
        raise ValueError("Unknown predictive variance convention " + str(variance))
    mean = loc.mean(axis=0)
    aleatoric = np.mean(scale ** 2, axis=0)
    epistemic = np.mean((loc - mean) ** 2, axis=0)
    if variance == "sample" and len(loc) > 1:
        epistemic *= len(loc) / (len(loc) - 1)
    total = aleatoric + epistemic
    return dict(mean=mean, std=np.sqrt(total), aleatoric_variance=aleatoric,
                epistemic_variance=epistemic, total_variance=total)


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
            std = prediction["std"]
            return (normal_absolute(prediction["mean"] - target, std)
                    - std / np.sqrt(np.pi)).mean()
        if kind == "quantiles":
            levels, values = prediction["levels"], prediction["quantiles"]
            residual = target - values
            loss = np.maximum(levels[:, None] * residual, (levels[:, None] - 1) * residual)
            return 2 * np.trapz(loss, x=levels, axis=0).mean()
        loc, scale = prediction["loc"], prediction["scale"]
        score = normal_absolute(loc - target, scale).mean(axis=0)
        for component, component_scale in zip(loc, scale):
            score -= normal_absolute(component - loc, np.hypot(component_scale, scale)).mean(axis=0) / (2 * len(loc))
        return score.mean()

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
        log_density = -normal_nll_elements(loc, scale, target, np.log)
        return (np.log(len(loc)) - logsumexp(log_density, axis=0)).mean()

    @staticmethod
    def interval(prediction, confidence):
        """Calculate central prediction interval bounds.

        Parameters
        ----------
        prediction : dict
            Validated predictive distribution in the format accepted by
            Evaluator.evaluate.
        confidence : float
            Central interval probability in (0, 1).

        Returns
        -------
        sequence of numpy.ndarray or None
            Lower and upper arrays of shape (observations,) in target units or None
            when unavailable.
        """
        tail = (1 - confidence) / 2
        levels = (tail, 1 - tail)
        kind = prediction["kind"]
        if kind == "gaussian":
            return [prediction["mean"] + ndtri(q) * prediction["std"] for q in levels]
        if kind == "samples":
            return np.percentile(prediction["samples"], np.asarray(levels) * 100, axis=0)
        if kind == "interval":
            if np.isclose(confidence, prediction["confidence"], rtol=0, atol=1e-12):
                return prediction["lower"], prediction["upper"]
            return None
        if kind == "quantiles":
            grid = prediction["levels"]
            if grid[0] > levels[0] + 1e-12 or grid[-1] < levels[-1] - 1e-12:
                return None
            return np.array([np.interp(levels, grid, col) for col in prediction["quantiles"].T]).T
        loc, scale = prediction["loc"], prediction["scale"]
        result = []
        for q in levels:
            low = (loc + ndtri(q) * scale).min(axis=0)
            high = (loc + ndtri(q) * scale).max(axis=0)
            for _ in range(40):
                mid = low / 2 + high / 2
                below = ndtr((mid - loc) / scale).mean(axis=0) < q
                low, high = np.where(below, mid, low), np.where(below, high, mid)
            result.append(low / 2 + high / 2)
        return result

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
        return np.mean((target >= lower) & (target <= upper))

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
        return abs(ProbabilisticMetrics.picp(target, interval) - confidence)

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
        return np.sqrt(np.mean(ProbabilisticMetrics.predictive_std(prediction) ** 2))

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
            pit = ndtr((target - prediction["mean"]) / prediction["std"])
        else:
            pit = ndtr((target - prediction["loc"]) / prediction["scale"]).mean(axis=0)
        scores = np.sort(2 * np.abs(pit - 0.5) if calibration_type == "interval" else pit)
        nominal = np.linspace(0, 1, calibration_bins)
        observed = np.searchsorted(scores, nominal, side="right") / len(scores)
        return np.sqrt(np.mean((observed - nominal) ** 2))

    @staticmethod
    def bayesrul_nll(target, prediction):
        """Score a Gaussian using the reference variance floor and omitted constant."""
        mean, std = ((prediction["loc"][0], prediction["scale"][0])
                     if prediction["kind"] == "gaussian_mixture"
                     else (prediction["mean"], prediction["std"]))
        variance = np.maximum(std ** 2, 1e-6)
        return 0.5 * np.mean(np.log(variance) + (target - mean) ** 2 / variance)

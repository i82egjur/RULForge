"""Summarize predictive distributions and construct central intervals."""
import numpy as np
from scipy.special import ndtr, ndtri


def normal_cdf(target, location, scale, *, mixture=False):
    """Evaluate a Gaussian CDF or average it over equally weighted components."""
    probabilities = ndtr((target - location) / scale)
    return probabilities.mean(axis=0) if mixture else probabilities


class PredictiveDistribution:
    @staticmethod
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

    @staticmethod
    def prediction_interval(prediction, confidence):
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
                below = normal_cdf(mid, loc, scale, mixture=True) < q
                low, high = np.where(below, mid, low), np.where(below, high, mid)
            result.append(low / 2 + high / 2)
        return result


gaussian_moments = PredictiveDistribution.gaussian_moments
prediction_interval = PredictiveDistribution.prediction_interval

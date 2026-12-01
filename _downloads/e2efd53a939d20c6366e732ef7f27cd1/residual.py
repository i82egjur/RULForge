"""Interpret native survival head outputs in original time units."""
import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc, gammaincc, gammaln
import torch
from rulforge.components.survival.losses.cox import cox_time_score

from rulforge.components.survival.losses.weibull import (
    COX,
    DISCRETE_GRID,
    WEIBULL,
    time_density_nll,
    weibull_log_hazard,
    weibull_log_time_ratio,
    weibull_nll,
    weibull_parameters,
)
from rulforge.components.survival.losses.discrete import (
    discrete_indices,
    discrete_log_mass,
    discrete_log_tail,
    interval_exposure,
    log_cumulative_sum,
    piecewise_rates,
    discrete_nll,
    piecewise_nll,
)


class SurvivalDistribution:
    """Batch of fitted conditional residual-lifetime distributions.

    Curves use shape (observations, times). A finite support horizon means the
    conditional tail past the horizon is unidentified. The surviving mass at
    that horizon is still available as ``tail_mass``.

    Parameters
    ----------
    output : torch.Tensor
        Network outputs with one row per observation and columns defined by
        the estimator's hazard or lifetime parameterization.
    fitted : dict
        Fitted model metadata containing the likelihood kind, time scale,
        training horizon, landmark, censoring information, bin edges and
        baseline hazard as applicable.
    """

    def __init__(self, output, fitted):
        self.kind = fitted["kind"]
        self.scale = fitted["scale"]
        self.training_horizon = fitted["horizon"]
        self.training_events = fitted.get("train_events")
        self.landmark = fitted["landmark"]
        self.censoring = fitted["censoring"]
        self.edges = fitted["edges"]
        self.baseline = fitted["baseline"]
        self._raw = output.detach().double().cpu()
        self._output = self._raw.numpy()
        self.horizon = None if self.kind in WEIBULL else self.training_horizon
        self._log_mass = None
        if not np.isfinite(self._output).all():
            raise FloatingPointError("Survival head outputs must be finite")
        if self.kind in WEIBULL:
            scale, self.shape = [value.numpy() for value in weibull_parameters(self._raw, self.kind)]
            self.alpha = scale * self.scale
            if not np.isfinite(self.alpha).all() or (self.alpha <= 0).any():
                raise FloatingPointError("Weibull scales must be finite and positive")
        elif self.kind in DISCRETE_GRID:
            self._log_mass = discrete_log_mass(self._raw, self.kind)
            self._log_tail = discrete_log_tail(self._log_mass.numpy())
            np.minimum(self._log_tail, 0., out=self._log_tail)
            self._log_tail[:, 0] = 0.
        elif self.kind == "piecewise_hazard":
            self._rates = piecewise_rates(self._raw).numpy() / self.scale

    def __len__(self):
        return len(self._output)

    @property
    def tail_mass(self):
        """Probability of surviving the fitted horizon, when one exists."""
        return None if self.horizon is None else self.survival([self.horizon])[:, 0]

    @property
    def risk_score(self):
        """Log relative hazard for proportional hazards models."""
        if self.kind in ("cox_ph", "cox_cc", "weibull_ph"):
            return self._output[:, 0].copy()
        return None

    def _cox_log_increments(self, rows):
        times, baseline = self.baseline
        score = self._output[rows, :1]
        if self.kind == "cox_time":
            score = cox_time_score(score, self._output[rows, 1:2], times / self.scale)
        return baseline + score

    def _log_survival(self, times, rows):
        if self.kind in WEIBULL:
            time = np.floor(times) if self.kind == "weibull_discrete" else times
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                return -np.exp(self.shape[rows, None] * weibull_log_time_ratio(time, self.alpha[rows, None], np.log))
        if self.kind in DISCRETE_GRID:
            index = np.searchsorted(self.edges, times, side="right") - 1
            return self._log_tail[rows][:, index]
        if self.kind == "piecewise_hazard":
            rates = self._rates[rows]
            exposure = interval_exposure(self.edges, times)
            return -np.dot(rates, exposure.T)
        time, _ = self.baseline
        index = np.searchsorted(time, times, side="right")
        increments = self._cox_log_increments(rows)
        prefix = log_cumulative_sum(increments.T).T
        zeros = np.full((len(prefix), 1), -np.inf)
        with np.errstate(over="ignore", under="ignore"):
            return -np.exp(np.concatenate((zeros, prefix), axis=1)[:, index])

    def survival(self, times, *, rows=slice(None)):
        """Return P(T > t). Times past the identified horizon yield NaN.

        Parameters
        ----------
        times : array-like
            Finite nonnegative query times in the original duration units.
        rows : slice or array-like
            Row selection that preserves the observation axis.

        Returns
        -------
        numpy.ndarray
            Conditional survival probabilities for the selected rows. Array with shape (observations, times).
        """
        times = SurvivalDistribution._time_vector(times)
        with np.errstate(under="ignore"):
            result = np.exp(self._log_survival(times, rows))
        if self.horizon is not None:
            result[:, times > self.horizon] = np.nan
        return result

    def cdf(self, times):
        """Return P(T <= t) in original units.

        Parameters
        ----------
        times : array-like
            Finite nonnegative query times in the original duration units.

        Returns
        -------
        numpy.ndarray
            Cumulative failure probabilities. Array with shape (observations, times). Times beyond fitted support yield NaN.
        """
        times = SurvivalDistribution._time_vector(times)
        result = -np.expm1(self._log_survival(times, slice(None)))
        if self.horizon is not None:
            result[:, times > self.horizon] = np.nan
        return result

    @property
    def event_mass(self):
        """Return mass at each fitted event-bin edge for finite discrete models."""
        return None if self._log_mass is None else self._log_mass[:, :-1].exp().numpy()

    def density(self, times):
        """Return the continuous event density when the model has one.

        Parameters
        ----------
        times : array-like
            Finite nonnegative query times in the original duration units.

        Returns
        -------
        numpy.ndarray
            Density in inverse duration units. Array with shape (observations, times). Discrete distributions yield NaN.
        """
        times = SurvivalDistribution._time_vector(times)
        if self.kind == "piecewise_hazard":
            return self.hazard(times) * self.survival(times)
        if self.kind not in ("weibull", "weibull_ph"):
            return np.full((len(self), len(times)), np.nan)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            shape = self.shape[:, None]
            log_ratio = weibull_log_time_ratio(times, self.alpha[:, None], np.log)
            log_ratio = np.where(shape == 1., 0., log_ratio)
            log_hazard = weibull_log_hazard(shape, self.alpha[:, None], log_ratio, np.log)
            log_survival = self._log_survival(times, slice(None))
            return np.exp(np.where(np.isneginf(log_survival), -np.inf, log_hazard + log_survival))

    def cumulative_hazard(self, times):
        """Return minus log survival, including jumps for discrete models.

        Parameters
        ----------
        times : array-like
            Finite nonnegative query times in the original duration units.

        Returns
        -------
        numpy.ndarray
            Integrated hazard. Array with shape (observations, times). Times beyond fitted support yield NaN.
        """
        times = SurvivalDistribution._time_vector(times)
        result = -self._log_survival(times, slice(None))
        if self.horizon is not None:
            result[:, times > self.horizon] = np.nan
        return result

    def hazard(self, times):
        """Return continuous rates or discrete conditional failure probabilities.

        Discrete probabilities apply at the selected bin edge or Cox jump time.
        At times between jumps the point hazard of a step distribution is zero.

        Parameters
        ----------
        times : array-like
            Finite nonnegative query times in the original duration units.

        Returns
        -------
        numpy.ndarray
            Event rates or discrete jump probabilities. Array with shape (observations, times).
        """
        times = SurvivalDistribution._time_vector(times)
        if self.kind in ("weibull", "weibull_ph"):
            with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
                shape, scale = self.shape[:, None], self.alpha[:, None]
                log_ratio = weibull_log_time_ratio(times, scale, np.log)
                return np.exp(weibull_log_hazard(shape, scale, np.where(shape == 1., 0., log_ratio), np.log))
        if self.kind == "piecewise_hazard":
            index = np.minimum(np.searchsorted(self.edges[1:], times, side="left"), len(self.edges) - 2)
            hazard = self._rates[:, index].copy()
        else:
            if self.kind == "weibull_discrete":
                jumps = (times > 0) & (times == np.floor(times))
                grid = times[jumps]
                with np.errstate(over="ignore", under="ignore"):
                    fraction = -np.expm1(self.shape[:, None] * np.log1p(-1. / grid[grid > 1]))
                    ratio = np.ones((len(self), len(grid)))
                    ratio[:, grid > 1] = fraction
                    increment = np.exp(self.shape[:, None] * weibull_log_time_ratio(grid, self.alpha[:, None], np.log)
                                       + np.log(ratio))
            else:
                knots = self.baseline[0] if self.kind in COX else self.edges[1:]
                jumps = np.isin(times, knots)
                index = np.searchsorted(knots, times[jumps])
                with np.errstate(over="ignore", under="ignore"):
                    if self.kind in COX:
                        increment = self._cox_log_increments(slice(None))[:, index]
                        increment = np.exp(increment)
                    else:
                        increment = self._log_tail[:, index] - self._log_tail[:, index + 1]
            hazard = np.zeros((len(self), len(times)))
            hazard[:, jumps] = -np.expm1(-increment)
        if self.horizon is not None:
            hazard[:, times > self.horizon] = np.nan
        return hazard

    def quantiles(self, probabilities):
        """Invert the CDF at probabilities strictly between zero and one.

        Parameters
        ----------
        probabilities : array-like
            Quantile levels strictly between zero and one.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations, levels). Unidentified quantiles yield NaN.
        """
        levels = np.atleast_1d(np.asarray(probabilities, dtype=np.float64))
        if levels.ndim != 1 or not ((levels > 0) & (levels < 1)).all() or not len(levels):
            raise ValueError("Quantile levels must lie strictly between zero and one")
        threshold = -np.log1p(-levels)
        if self.kind in WEIBULL:
            with np.errstate(over="ignore", under="ignore"):
                values = np.exp(np.log(self.alpha[:, None]) + np.log(threshold) / self.shape[:, None])
            if self.kind == "weibull_discrete":
                nearest = np.rint(values)
                # Avoid a one-bin jump when a computed boundary differs by rounding alone.
                values = np.where(np.isclose(values, nearest, rtol=0, atol=1e-12), nearest, values)
                values = np.maximum(1., np.ceil(values))
            return np.where(np.isfinite(values), values, np.nan)
        knots = self.baseline[0] if self.kind in COX else self.edges[1:]
        cumulative = self.cumulative_hazard(knots)
        result = np.full((len(self), len(levels)), np.nan)
        for row, hazard in enumerate(cumulative):
            index = np.searchsorted(hazard, threshold, side="left")
            valid = index < len(knots)
            selected = index[valid]
            if self.kind == "piecewise_hazard":
                start = np.r_[0., hazard[:-1]][selected]
                result[row, valid] = self.edges[selected] + (threshold[valid] - start) / self._rates[row, selected]
            else:
                result[row, valid] = knots[selected]
        return result

    def median(self):
        """Return the median wherever identified.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations,). Unidentified medians yield NaN.
        """
        return self.quantiles([0.5])[:, 0]

    def interval(self, confidence=0.9):
        """Return equal-tailed bounds in a (2, observations) array.

        Parameters
        ----------
        confidence : float
            Central probability strictly between zero and one.

        Returns
        -------
        numpy.ndarray
            Array with shape (2, observations), with lower bounds followed by upper bounds.
        """
        if not 0. < confidence < 1.:
            raise ValueError("Confidence must lie strictly between zero and one")
        lower = (1. - confidence) / 2.
        return self.quantiles([lower, 1. - lower]).T

    def mean(self):
        """Return the unrestricted mean when the full tail is modeled.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations,). Models with unidentified tails yield NaN.
        """
        if self.kind == "weibull_discrete":
            return SurvivalDistribution._discrete_weibull_mean(self.alpha, self.shape)
        if self.kind in WEIBULL:
            with np.errstate(over="ignore", under="ignore"):
                mean = np.exp(np.log(self.alpha) + gammaln(1. + 1. / self.shape))
            return np.where(np.isfinite(mean), mean, np.nan)
        return np.full(len(self), np.nan)

    def restricted_mean(self, horizon):
        """Integrate survival from zero through a known horizon.

        Parameters
        ----------
        horizon : float
            Integration limit in original units within fitted support.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations,). Each value represents expected lifetime truncated at the horizon.
        """
        horizon = float(horizon)
        SurvivalDistribution._time_vector(horizon)
        if self.horizon is not None and horizon > self.horizon:
            raise ValueError("Restricted mean horizon exceeds the fitted support")
        if self.kind == "weibull_discrete":
            return SurvivalDistribution._discrete_weibull_mean(self.alpha, self.shape, horizon)
        if self.kind in WEIBULL:
            return SurvivalDistribution._weibull_integral(self.alpha, self.shape, horizon)
        knots = self.baseline[0] if self.kind in COX else self.edges[1:]
        grid = np.r_[0., knots[knots < horizon], horizon]
        widths = np.diff(grid)
        survival = self.survival(grid[:-1])
        if self.kind == "piecewise_hazard":
            rates = self._rates[:, :len(widths)]
            widths = -np.expm1(-rates * widths) / rates
        return (survival * widths).sum(axis=1)

    def point(self):
        """Return expected residual life, or fitted-horizon RMST when needed.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations,). Values are expressed in the original duration units.
        """
        return self.mean() if self.horizon is None else self.restricted_mean(self.horizon)

    def negative_log_likelihood(self, duration, event):
        """Return row-wise full predictive likelihood scores in observation units.

        Parameters
        ----------
        duration : array-like
            One observed follow-up duration per prediction row.
        event : array-like
            One indicator per row. Use one for failure and zero for censoring.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations,). Cox models and unsupported observations yield NaN.
        """
        duration = SurvivalDistribution._time_vector(duration)
        event = np.asarray(event)
        if duration.shape != (len(self),) or event.shape != duration.shape or not np.isin(event, (0, 1)).all():
            raise ValueError("Provide one duration and binary event indicator per prediction")
        result = np.full(len(self), np.nan)
        if self.kind in COX:
            return result
        if self.kind in DISCRETE_GRID or self.kind == "piecewise_hazard":
            supported = duration <= self.horizon
        elif self.kind == "weibull_discrete":
            supported = duration == np.round(duration)
        else:
            supported = (duration > 0) | (event == 0)
        observed = torch.from_numpy(duration[supported] / self.scale)
        indicator = torch.from_numpy(event[supported].astype(np.int64))
        indices = np.flatnonzero(supported).tolist()
        if not indices:
            return result
        if self.kind in WEIBULL:
            step = 1. / self.scale if self.kind == "weibull_discrete" else None
            alpha = torch.from_numpy(self.alpha[supported] / self.scale)
            shape = torch.from_numpy(self.shape[supported])
            scores = weibull_nll(alpha, shape, observed, indicator, step)
            if step is None:
                scores = time_density_nll(scores, indicator, self.scale)
        elif self.kind == "piecewise_hazard":
            edges = torch.from_numpy(self.edges / self.scale)
            scores = piecewise_nll(self._raw[indices], edges, observed, indicator)
            scores = time_density_nll(scores, indicator, self.scale)
        else:
            event_bin, complete = discrete_indices(self.edges, duration[supported])
            scores = discrete_nll(self._log_mass[indices], torch.from_numpy(event_bin),
                                  torch.from_numpy(complete), indicator)
        result[supported] = scores.numpy()
        return result

    def crps(self, duration, *, rows=slice(None)):
        """Return ordinary CRPS where the full distribution is specified.

        Parameters
        ----------
        duration : array-like
            One observed failure duration per selected row.
        rows : slice or array-like
            Row selection that preserves the observation axis.

        Returns
        -------
        numpy.ndarray
            Array with shape (observations,). Incomplete lifetime distributions yield NaN.
        """
        duration = SurvivalDistribution._time_vector(duration)
        size = len(self._output[rows])
        if duration.shape != (size,):
            raise ValueError("Provide one outcome per prediction")
        if self.kind not in WEIBULL or not len(duration):
            return np.full(size, np.nan)
        scale, shape = self.alpha[rows], self.shape[rows]
        with np.errstate(over="ignore", under="ignore"):
            alpha = np.exp(np.log(scale) - np.log(2.) / shape)
        if self.kind == "weibull_discrete":
            integrated = SurvivalDistribution._discrete_weibull_mean
            minimum = integrated(alpha, shape)
            floor = duration == np.floor(duration)
        else:
            integrated = SurvivalDistribution._weibull_integral
            with np.errstate(divide="ignore", over="ignore", under="ignore"):
                minimum = np.exp(np.log(scale) - np.log(2.) / shape + gammaln(1. + 1. / shape))
            floor = np.ones(size, dtype=bool)
        out = np.full(size, np.nan)
        for i in np.flatnonzero(floor):
            partial = integrated(scale[i:i+1], shape[i:i+1], duration[i])[0]
            out[i] = max(0., duration[i] - 2. * partial + minimum[i]) if np.isfinite(partial + minimum[i]) else np.nan
        return out

    @staticmethod
    def _time_vector(values):
        times = np.atleast_1d(np.asarray(values, dtype=np.float64))
        if times.ndim != 1 or not np.isfinite(times).all() or (times < 0).any():
            raise ValueError("Times must be a finite nonnegative vector")
        return times

    @staticmethod
    def _weibull_integral(scale, shape, horizon):
        if horizon == 0:
            return np.zeros_like(scale)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            log_mean = np.log(scale) + gammaln(1. + 1. / shape)
            upper = np.exp(shape * (np.log(horizon) - np.log(scale)))
            result = np.exp(log_mean + np.log(gammainc(1. / shape, upper)))
        bad = ~np.isfinite(result) | (result <= 0) | (result > horizon * (1. + 1e-10))
        for i in np.flatnonzero(bad):
            log_scale = np.log(scale[i])
            beta = shape[i]

            def survival(fraction):
                log_h = beta * (np.log(horizon) + np.log(fraction) - log_scale)
                return np.exp(-np.exp(min(log_h, 709.)))

            result[i] = horizon * quad(survival, 0., 1.)[0]
        return np.minimum(result, horizon)

    @staticmethod
    def _discrete_weibull_mean(scale, shape, horizon=None):
        """Sum lattice survival, checking a decreasing-function tail bound."""
        if horizon == 0:
            return np.zeros_like(scale)
        total = np.zeros_like(scale)
        active = np.ones(len(scale), dtype=bool)
        log_scale = np.log(scale)
        log_mean = log_scale + gammaln(1. + 1. / shape)
        end = min(int(np.ceil(horizon)), 100000) if horizon is not None else 100000
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            for start in range(0, end, 512):
                stop = min(end, start + 512)
                points = np.arange(start, stop, dtype=np.float64)
                weights = 1. if horizon is None else np.minimum(1., horizon - points)
                hazard = np.exp(shape[active, None] * (np.log(points) - log_scale[active, None]))
                total[active] += (np.exp(-hazard) * weights).sum(axis=1)
                upper = np.exp(shape[active] * (np.log(stop - 1.) - log_scale[active]))
                tail = np.exp(log_mean[active] + np.log(gammaincc(1. / shape[active], upper)))
                tail = np.where(np.isfinite(log_mean[active]) & (log_mean[active] < 700), tail, np.inf)
                active[active] = ~(tail <= 1e-9 * np.maximum(1., total[active]))
                if not active.any():
                    break
        if horizon is None or horizon > end:
            total[active] = np.nan
        return total

"""Censor-aware metrics for fitted residual-lifetime distributions."""
import numpy as np

from rulforge.core._numerics import trapezoid
from rulforge.core.distances import squared_difference
from .probabilistic import ProbabilisticMetrics as P


class SurvivalMetrics:
    @staticmethod
    def survival_concordance(distribution, duration, event):
        """Return strict-time comparable-pair concordance and its pair count."""
        risk = distribution.risk_score
        credit, count = 0., 0
        for i in np.flatnonzero(event):
            later = np.flatnonzero(duration > duration[i])
            if not len(later):
                continue
            if risk is None:
                scores = -distribution.survival(duration[i], rows=np.r_[i, later])[:, 0]
                if not np.isfinite(scores).all():
                    continue
                difference = scores[0] - scores[1:]
            else:
                difference = risk[i] - risk[later]
            tied = np.isclose(difference, 0., rtol=0., atol=1e-12)
            credit += (difference[~tied] > 0.).sum() + 0.5 * tied.sum()
            count += len(later)
        return (float(credit / count) if count else np.nan), count

    @staticmethod
    def _censoring_probability(censoring, times, side):
        steps, probabilities = censoring
        index = np.searchsorted(steps, times, side=side)
        return np.r_[1., probabilities][index]

    @staticmethod
    def integrated_brier_score(distribution, duration, event, times=None):
        """Return normalized IPCW Brier area and its integration grid."""
        censoring = distribution.censoring
        if censoring is None:
            return np.nan, np.array([])
        support = min(distribution.training_horizon, duration.max())
        if distribution.horizon is not None:
            support = min(support, distribution.horizon)
        zero_at = censoring[0][censoring[1] <= 0]
        if len(zero_at):
            support = min(support, np.nextafter(zero_at[0], -np.inf))
        if times is None:
            if support <= 0:
                return np.nan, np.array([])
            times = np.linspace(0., support, 65)
        else:
            times = np.asarray(times, dtype=np.float64)
            if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
                    or times[0] < 0 or (np.diff(times) <= 0).any()):
                raise ValueError("evaluation_times must be an increasing, nonnegative finite grid")
            if times[-1] > support:
                return np.nan, times
        at_time = SurvivalMetrics._censoring_probability(censoring, times, "right")
        before_event = SurvivalMetrics._censoring_probability(censoring, duration, "left")
        if (at_time <= 0).any() or (before_event[event & (duration <= times[-1])] <= 0).any():
            return np.nan, times
        curve = distribution.survival(times)
        brier = []
        for column, time in enumerate(times):
            survived = duration > time
            failed = event & (duration <= time)
            residual = curve[:, column]
            contribution = (squared_difference(1., residual[survived]).sum() / at_time[column]
                            + (squared_difference(residual[failed]) / before_event[failed]).sum())
            brier.append(contribution / len(duration))
        return trapezoid(brier, times) / (times[-1] - times[0]), times

    @staticmethod
    def survival_metrics(distribution, duration, event, requested, confidence,
                         trajectory_ids, timestamps, evaluation_times):
        """Evaluate registered survival metrics and report observation support."""
        cohort = (trajectory_ids is None or len(set(trajectory_ids)) == len(duration))
        if timestamps is not None:
            cohort = cohort and (timestamps == timestamps[0]).all()
            same_landmark = timestamps[0] == distribution.landmark
        else:
            same_landmark = True
        metadata = dict(kind=distribution.kind, horizon=distribution.horizon,
                        training_follow_up=distribution.training_horizon,
                        training_events=distribution.training_events,
                        point="mean" if distribution.horizon is None else "restricted_mean",
                        observed_failures=int(event.sum()), right_censored=int((~event).sum()),
                        point_target="observed failure duration",
                        likelihood_target="observed event or right-censoring duration")
        results = {}
        score_functions = dict(picp=P.picp, nmpiw=P.nmpiw,
                               mpiw=lambda y, bounds: P.mpiw(bounds),
                               reliability_score=lambda y, bounds: P.reliability_score(y, bounds, confidence))
        interval = None
        if event.any() and requested.intersection(score_functions):
            interval = distribution.interval(confidence)[:, event]
        for name in requested:
            value, reason = np.nan, None
            if name == "nll":
                scores = distribution.negative_log_likelihood(duration, event)
                metadata["nll_scored_observations"] = int(np.isfinite(scores).sum())
                if np.isfinite(scores).all():
                    value = scores.mean()
                else:
                    reason = "Full predictive likelihood is unavailable for at least one outcome"
            elif name == "crps":
                scores = distribution.crps(duration[event], rows=np.flatnonzero(event))
                if len(scores) and np.isfinite(scores).all():
                    value = scores.mean()
                else:
                    reason = "Ordinary CRPS requires observed failures and full tail support"
            elif name in score_functions:
                if interval is not None and np.isfinite(interval).all():
                    if name != "nmpiw" or np.ptp(duration[event]) > 0:
                        value = score_functions[name](duration[event], interval)
                    else:
                        reason = "Observed failure times have zero range"
                else:
                    reason = "Observed failures and identified prediction interval endpoints are required"
            elif name == "survival_concordance":
                pairs = 0
                if cohort:
                    value, pairs = SurvivalMetrics.survival_concordance(distribution, duration, event)
                metadata["concordance_pairs"] = pairs
                if not pairs:
                    reason = "Strict comparable pairs at a common landmark are required"
            elif name == "integrated_brier_score":
                if cohort and same_landmark:
                    value, times = SurvivalMetrics.integrated_brier_score(distribution, duration, event, evaluation_times)
                    if len(times):
                        metadata["brier_grid"] = times.tolist()
                if not np.isfinite(value):
                    reason = "A common matched landmark, training censoring weights and positive grid support are required"
            else:
                continue
            results[name] = dict(value=float(value), status="ok" if np.isfinite(value) else "not_applicable",
                                 reason=reason)
        return results, metadata


survival_concordance = SurvivalMetrics.survival_concordance
integrated_brier_score = SurvivalMetrics.integrated_brier_score
survival_metrics = SurvivalMetrics.survival_metrics

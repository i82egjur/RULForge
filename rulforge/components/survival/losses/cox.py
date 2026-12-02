import numpy as np
import torch
from rulforge.components.survival.losses.discrete import log_cumulative_sum


def cox_time_score(intercept, slope, scaled_time):
    """Evaluate the linear time-varying log risk on broadcast-compatible inputs."""
    return intercept + slope * scaled_time


class CoxLikelihood:
    """Cox partial likelihoods with shared risk sets and time-dependent variants."""

    @staticmethod
    def cox_risk_sets(duration):
        """Sort times descending and return the final row of each tied risk set.

        Parameters
        ----------
        duration : numpy.ndarray
            Observed residual durations of shape (observations,).

        Returns
        -------
        tuple of numpy.ndarray
            Descending sort indices and inclusive risk-set endpoints in the
            sorted order. Equal durations share an endpoint.
        """
        order = np.argsort(-duration, kind="mergesort")
        times = duration[order]
        starts = np.r_[0, np.flatnonzero(np.diff(times)) + 1]
        ends = np.r_[starts[1:], len(times)] - 1
        return order, np.repeat(ends, np.diff(np.r_[starts, len(times)]))

    @staticmethod
    def cox_ph_nll(scores, duration, event):
        """Breslow negative log partial likelihood, averaged over failures.

        Parameters
        ----------
        scores : torch.Tensor
            One log risk score per observation, in duration order.
        duration : numpy.ndarray
            Observed residual durations of shape (observations,).
        event : numpy.ndarray
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.

        Returns
        -------
        torch.Tensor
            Scalar negative log partial likelihood, averaged over failures.
            Returns a differentiable zero when there are no failures.
        """
        order, endpoints = CoxLikelihood.cox_risk_sets(duration)
        scores = scores.reshape(-1)[order.tolist()]
        selected = np.flatnonzero(event[order]).tolist()
        if not selected:
            return scores.sum() * 0
        denominator = log_cumulative_sum(scores)
        return (denominator[endpoints[selected].tolist()] - scores[selected]).mean()

    @staticmethod
    def cox_cc_nll(scores, duration, event, rng, controls):
        """Nested case-control likelihood with uniform controls, without replacement.

        Parameters
        ----------
        scores : torch.Tensor
            One log risk score per observation, in duration order.
        duration : numpy.ndarray
            Observed residual durations of shape (observations,).
        event : numpy.ndarray
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.
        rng : object
            Random generator for uniform control draws.
        controls : int
            Maximum number of at-risk controls per failure.

        Returns
        -------
        torch.Tensor
            Scalar negative log partial likelihood, averaged over failures.
            Returns a differentiable zero when there are no failures.
        """
        scores = scores.reshape(-1)
        terms = []
        for case in np.flatnonzero(event):
            candidates = np.flatnonzero(duration >= duration[case])
            candidates = candidates[candidates != case]
            sampled = rng.choice(candidates, min(controls, len(candidates)), replace=False)
            risk = scores[np.r_[case, sampled].tolist()]
            terms.append(torch.logsumexp(risk, dim=0) - risk[0])
        return torch.stack(terms).mean() if terms else scores.sum() * 0

    @staticmethod
    def cox_time_nll(coefficients, duration, event, scale):
        """Exact Cox risk sets with a covariate-specific linear residual-time effect.

        Parameters
        ----------
        coefficients : torch.Tensor
            Log-risk intercept and slope in columns, with shape (observations,
            2).
        duration : numpy.ndarray
            Observed residual durations of shape (observations,).
        event : numpy.ndarray
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.
        scale : float
            Positive residual-time divisor for the slope term.

        Returns
        -------
        torch.Tensor
            Scalar negative log partial likelihood, averaged over failures.
            Returns a differentiable zero when there are no failures.
        """
        values = coefficients.detach()
        derivative = torch.zeros_like(values)
        loss = values.new_zeros(())
        failures = int(event.sum())
        if not failures:
            return coefficients.sum() * 0
        for time in np.unique(duration[event != 0]):
            risk = np.flatnonzero(duration >= time).tolist()
            deaths = np.flatnonzero((duration == time) & (event != 0)).tolist()
            ratio = time / scale
            at_risk = cox_time_score(values[risk, 0], values[risk, 1], ratio)
            at_event = cox_time_score(values[deaths, 0], values[deaths, 1], ratio)
            log_denominator = torch.logsumexp(at_risk, dim=0)
            weights = len(deaths) * (at_risk - log_denominator).exp()
            derivative[risk, 0] += weights
            derivative[risk, 1] += ratio * weights
            derivative[deaths, 0] -= 1.
            derivative[deaths, 1] -= ratio
            loss += (log_denominator - at_event).sum()
        return (loss + ((coefficients - values) * derivative).sum()) / failures


cox_risk_sets = CoxLikelihood.cox_risk_sets
cox_ph_nll = CoxLikelihood.cox_ph_nll
cox_cc_nll = CoxLikelihood.cox_cc_nll
cox_time_nll = CoxLikelihood.cox_time_nll

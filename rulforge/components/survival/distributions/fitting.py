"""Fit time support, censoring survival and the Cox baseline."""

import numpy as np

from rulforge.components.survival.losses.cox import cox_risk_sets, cox_time_score
from rulforge.components.survival.losses.discrete import log_cumulative_sum
from rulforge.components.survival.losses.weibull import COX, DISCRETE_GRID


def reverse_kaplan_meier(duration, event):
    """Fit censoring survival with observed failures removed before tied censors."""
    times, inverse, counts = np.unique(duration, return_inverse=True, return_counts=True)
    censored = np.bincount(inverse, weights=1 - event, minlength=len(times))
    risk = np.cumsum(counts[::-1])[::-1] - (counts - censored)
    fraction = np.divide(censored, risk, out=np.zeros_like(censored), where=risk > 0)
    return times, np.cumprod(1. - fraction)

def breslow_baseline(output, duration, event, kind, scale):
    """Return event times and log baseline increments using training risk sets."""
    times = np.unique(duration[event != 0])
    if kind != "cox_time":
        order, ends = cox_risk_sets(duration)
        log_risk = log_cumulative_sum(output[order, 0])
        died = np.flatnonzero(event[order])
        matching = np.searchsorted(times, duration[order[died]])
        denominators = np.empty(len(times))
        denominators[matching] = log_risk[ends[died]]
        return times, np.log(np.bincount(matching, minlength=len(times))) - denominators
    increments = []
    for time in times:
        at_risk = output[duration >= time]
        score = cox_time_score(at_risk[:, 0], at_risk[:, 1], time / scale)
        failures = ((duration == time) & (event != 0)).sum()
        increments.append(np.log(failures) - np.logaddexp.reduce(score))
    return times, np.asarray(increments)

def time_geometry(train, kind, bins):
    duration, event = train["duration"], train["event"]
    maximum = float(duration.max())
    positive = duration[duration > 0]
    if not len(positive):
        raise ValueError("Survival fitting requires some positive observed follow-up")
    if kind in COX and not event.any():
        raise ValueError("Cox training requires observed failures to identify a baseline")
    if kind in COX + ("weibull", "weibull_ph") and ((duration == 0) & (event != 0)).any():
        raise ValueError("This continuous formulation requires positive failure durations")
    edges = None
    if kind in DISCRETE_GRID or kind == "piecewise_hazard":
        edges = np.linspace(0., maximum, num=bins + 1)
        if (np.diff(edges) <= 0).any():
            raise ValueError("The training time range is too small for the requested bins")
    return float(positive.mean()), maximum, edges

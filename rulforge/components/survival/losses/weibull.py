"""Right-censored event-time objectives, in native PyTorch."""

import math

import torch
from torch.nn import functional as F


DISCRETE_GRID = ("pmf", "mtlr", "logistic_hazard", "deephit", "bce_survival")
WEIBULL = ("weibull", "weibull_discrete", "weibull_ph")
COX = ("cox_ph", "cox_cc", "cox_time")


def weibull_log_time_ratio(duration, scale, log):
    """Compute log(t/alpha) without forming an intermediate ratio."""
    return log(duration) - log(scale)


def weibull_log_hazard(shape, scale, log_ratio, log):
    """Compute the continuous log hazard from the log time ratio."""
    return log(shape) - log(scale) + (shape - 1) * log_ratio


def time_density_nll(score, event, scale):
    """Convert normalized-time NLL to original units on the event rows."""
    return score + event.type_as(score) * math.log(scale)


class WeibullLikelihood:
    """Parameterize Weibull survival and score observed or right-censored follow-up."""

    @staticmethod
    def weibull_parameters(output, kind):
        """Return scale and shape in the normalized time coordinate.

        Parameters
        ----------
        output : torch.Tensor
            Raw output of shape (observations, 2), or (observations, 3) for the
            proportional-hazards head.
        kind : str
            Weibull formulation. The weibull_ph setting uses the risk, baseline
            log scale and raw shape columns.

        Returns
        -------
        tuple of torch.Tensor
            Positive scale and shape tensors, each of shape (observations,).
        """
        if kind == "weibull_ph":
            shape = F.softplus(output[:, 2]) + 1e-8
            scale = torch.exp(output[:, 1] - output[:, 0] / shape)
        else:
            scale = torch.exp(output[:, 0])
            shape = F.softplus(output[:, 1]) + 1e-8
        return scale, shape

    @staticmethod
    def weibull_nll(scale, shape, duration, event, step=None):
        """Continuous density or discrete upper-bound interval likelihood per row.

        Parameters
        ----------
        scale : torch.Tensor
            Positive scale vector in normalized time units.
        shape : torch.Tensor
            Positive shape vector, one value per observation.
        duration : torch.Tensor
            Observed residual duration vector in normalized time units.
        event : torch.Tensor
            Indicator vector containing one for failure and zero for censoring.
        step : float or None
            Width of an event interval in normalized time units. None uses the
            continuous density.

        Returns
        -------
        torch.Tensor
            Unreduced negative log likelihood of shape (observations,). Events
            contribute a density or interval probability and censored rows
            contribute survival.
        """
        if step is None:
            positive = duration > 0
            if ((event != 0) & (duration == 0)).any().item():
                raise ValueError("Continuous Weibull failures require positive duration")
            ratio = weibull_log_time_ratio(torch.where(positive, duration, torch.ones_like(duration)), scale, torch.log)
            cumulative = torch.exp(shape * ratio) * positive.type_as(scale)
            log_hazard = weibull_log_hazard(shape, scale, ratio, torch.log)
            return cumulative - event.type_as(scale) * log_hazard

        # Event durations label completed intervals. Zero is coarsened into
        # the first event interval, while a zero-duration censor has no exposure.
        observed = event != 0
        upper = torch.where(observed, torch.clamp(duration, min=step), duration)
        positive = upper > 0
        safe_upper = torch.where(positive, upper, torch.ones_like(upper))
        log_h = shape * weibull_log_time_ratio(safe_upper, scale, torch.log)
        cumulative = log_h.exp() * positive.type_as(scale)
        upper = torch.where(observed, upper, torch.full_like(upper, step))
        lower = upper - step
        interior = lower > 0
        fraction = torch.where(interior, -step / upper, torch.zeros_like(upper))
        delta_fraction = torch.where(interior, -torch.expm1(shape * torch.log1p(fraction)),
                                     torch.ones_like(upper))
        log_delta = log_h + delta_fraction.log()
        # log(1 - exp(-exp(a))) is a in the small-increment limit. Evaluating
        # the central branch on a safe domain keeps both branches differentiable.
        delta = torch.exp(torch.clamp(log_delta, min=-35., max=6.))
        log_event = torch.where(log_delta < -35., log_delta, (-torch.expm1(-delta)).log())
        lower_log_ratio = weibull_log_time_ratio(torch.where(interior, lower, torch.ones_like(lower)), scale, torch.log)
        lower_hazard = torch.exp(shape * lower_log_ratio) * interior.type_as(scale)
        return torch.where(observed, lower_hazard - log_event, cumulative)


weibull_parameters = WeibullLikelihood.weibull_parameters
weibull_nll = WeibullLikelihood.weibull_nll

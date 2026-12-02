import numpy as np
import torch
from torch.nn import functional as F


def log_cumulative_sum(scores):
    """Stable inclusive prefix log-sum-exp along axis zero."""
    if isinstance(scores, np.ndarray):
        return np.logaddexp.accumulate(scores, axis=0)
    length = len(scores)
    offset = 1
    while offset < length:
        block = torch.stack((scores[offset:], scores[:-offset]), dim=0)
        scores = torch.cat((scores[:offset], torch.logsumexp(block, dim=0)))
        offset *= 2
    return scores


def discrete_log_tail(log_mass):
    """Sum mass at or beyond each bin using the backend's stable cumulative sum."""
    if isinstance(log_mass, np.ndarray):
        return log_cumulative_sum(log_mass[:, ::-1].T).T[:, ::-1]
    return log_cumulative_sum(log_mass.t().flip([0])).flip([0]).t()


def log_survival_from_logits(output):
    """Return log survival after each conditional-hazard interval."""
    return -F.softplus(output).cumsum(dim=1)


def piecewise_rates(output):
    """Transform raw logits to positive hazard rates per normalized time unit."""
    return F.softplus(output) + 1e-8


def interval_exposure(edges, duration):
    """Return time spent in each interval for each supplied duration."""
    widths = edges[1:] - edges[:-1]
    elapsed = duration[:, None] - edges[:-1]
    if isinstance(edges, np.ndarray):
        return np.clip(elapsed, 0., widths)
    return torch.max(torch.zeros_like(elapsed), torch.min(elapsed, widths))


class DiscreteLikelihood:
    """Likelihood and ranking operations for discretized event-time distributions."""

    @staticmethod
    def discrete_log_mass(output, kind):
        """Return log masses at right edges, followed by log tail mass.

        Parameters
        ----------
        output : torch.Tensor
            Raw model logits of shape (observations, bins).
        kind : str
            Select conditional hazards, MTLR reverse cumulative logits, or
            direct PMF logits.

        Returns
        -------
        torch.Tensor
            Normalized log masses of shape (observations, bins + 1), including a
            tail column.
        """
        if kind in ("logistic_hazard", "bce_survival"):
            return DiscreteLikelihood._hazard_log_mass(output, log_survival_from_logits(output))
        if kind == "mtlr":
            output = output.flip([1]).cumsum(dim=1).flip([1])
        return F.log_softmax(torch.cat((output, torch.zeros_like(output[:, :1])), dim=1), dim=1)

    @staticmethod
    def _hazard_log_mass(output, log_survival):
        start = torch.cat((torch.zeros_like(output[:, :1]), log_survival[:, :-1]), dim=1)
        return torch.cat((start - F.softplus(-output), log_survival[:, -1:]), dim=1)

    @staticmethod
    def discrete_indices(edges, duration):
        """Event rounds up to an edge; censoring contributes completed intervals.

        Parameters
        ----------
        edges : numpy.ndarray
            Ordered interval edges of shape (bins + 1,), beginning at zero.
        duration : numpy.ndarray
            Observed residual durations of shape (observations,).

        Returns
        -------
        tuple of numpy.ndarray
            Event-bin indices and numbers of fully completed intervals, each of
            shape (observations,).
        """
        event = np.maximum(0, np.searchsorted(edges, duration, side="left") - 1)
        censor = np.searchsorted(edges, duration, side="right") - 1
        return event, censor

    @staticmethod
    def discrete_nll(log_mass, event_bin, survived, event):
        """Exact-bin event likelihood or probability of survival past completed bins.

        Parameters
        ----------
        log_mass : torch.Tensor
            Log mass matrix of shape (observations, bins + 1), including the
            terminal tail column.
        event_bin : torch.Tensor
            Integer vector of event-bin indices, one per observation.
        survived : torch.Tensor
            Integer vector counting completed bins at the observed endpoint.
        event : torch.Tensor
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.

        Returns
        -------
        torch.Tensor
            One negative log likelihood contribution per observation.
        """
        log_tail = discrete_log_tail(log_mass)
        rows = torch.arange(len(event), device=log_mass.device)
        log_censor = torch.where(survived != 0, log_tail[rows, survived], torch.zeros_like(log_mass[:, 0]))
        return -torch.where(event != 0, log_mass[rows, event_bin], log_censor)

    @staticmethod
    def binary_survival_nll(output, event_bin, survived, event):
        """Censored per-time BCE with monotone survival induced by conditional hazards.

        Parameters
        ----------
        output : torch.Tensor
            Raw model logits of shape (observations, bins).
        event_bin : torch.Tensor
            Integer vector of event-bin indices, one per observation.
        survived : torch.Tensor
            Integer vector counting completed bins at the observed endpoint.
        event : torch.Tensor
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.

        Returns
        -------
        torch.Tensor
            Per-observation binary cross entropy averaged over all grid
            intervals, with unknown outcomes contributing zero.
        """
        log_survival = log_survival_from_logits(output)
        log_mass = DiscreteLikelihood._hazard_log_mass(output, log_survival)
        log_event = log_cumulative_sum(log_mass[:, :-1].t()).t()
        steps = torch.arange(output.size(1), device=output.device)[None, :]
        alive = steps < torch.where(event != 0, event_bin, survived)[:, None]
        known_event = (event[:, None] != 0) & (alive == 0)
        loss = torch.where(alive, -log_survival, torch.zeros_like(output))
        loss = torch.where(known_event, -log_event, loss)
        return loss.mean(dim=1)

    @staticmethod
    def piecewise_nll(output, edges, duration, event):
        """Density contribution from the event interval and all observed exposure.

        Parameters
        ----------
        output : torch.Tensor
            Raw model logits of shape (observations, bins).
        edges : torch.Tensor
            Ordered interval edges of shape (bins + 1,), beginning at zero.
        duration : torch.Tensor
            Observed residual durations of shape (observations,).
        event : torch.Tensor
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.

        Returns
        -------
        torch.Tensor
            One negative log likelihood contribution per observation.
        """
        rate = piecewise_rates(output)
        exposure = interval_exposure(edges, duration)
        masks = (duration[:, None] > edges[1:]).long()
        index = masks.sum(dim=1)
        rows = torch.arange(len(event), device=output.device)
        return (rate * exposure).sum(dim=1) - event.type_as(rate) * rate[rows, index].log()

    @staticmethod
    def deephit_ranking(log_mass, event_bin, survived, duration, event, sigma, block=32):
        """Mean exponential ranking penalty over strict comparable pairs.

        Accumulate first derivatives from bounded pair blocks before connecting the
        scalar to the training graph. This computes the exact first-order gradient
        without retaining a graph or a matrix for the complete cohort of pairs.

        Parameters
        ----------
        log_mass : torch.Tensor
            Log mass matrix of shape (observations, bins + 1), including the
            terminal tail column.
        event_bin : numpy.ndarray
            Integer vector of event-bin indices, one per observation.
        survived : numpy.ndarray
            Integer vector counting completed bins at the observed endpoint.
        duration : numpy.ndarray
            Observed residual durations of shape (observations,).
        event : numpy.ndarray
            Event indicators of shape (observations,), with one for failure and
            zero for right censoring.
        sigma : float
            Positive temperature in the exponential pair penalty.
        block : int
            Maximum comparison-block length.

        Returns
        -------
        torch.Tensor
            Scalar loss averaged over comparable pairs, or differentiable zero
            when none exist.
        """
        cumulative = log_mass[:, :-1].exp().cumsum(dim=1)
        values = cumulative.detach()
        gradient = torch.zeros_like(values)
        penalty = values.new_zeros(())
        count = 0
        comparable_bin = np.where(event != 0, event_bin, survived)
        for index in np.flatnonzero(event):
            time_bin = event_bin[index]
            for start in range(0, len(duration), block):
                subset = slice(start, start + block)
                later = np.flatnonzero((duration[subset] > duration[index]) &
                                       (comparable_bin[subset] > time_bin)) + start
                if not len(later):
                    continue
                later = later.tolist()
                pair = torch.exp((values[later, time_bin] - values[index, time_bin]) / sigma)
                penalty += pair.sum()
                gradient[later, time_bin] += pair / sigma
                gradient[index, time_bin] -= pair.sum() / sigma
                count += len(later)
        if not count:
            return cumulative.sum() * 0
        return (penalty + ((cumulative - values) * gradient).sum()) / count


discrete_log_mass = DiscreteLikelihood.discrete_log_mass
discrete_indices = DiscreteLikelihood.discrete_indices
discrete_nll = DiscreteLikelihood.discrete_nll
binary_survival_nll = DiscreteLikelihood.binary_survival_nll
piecewise_nll = DiscreteLikelihood.piecewise_nll
deephit_ranking = DiscreteLikelihood.deephit_ranking

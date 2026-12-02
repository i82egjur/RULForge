"""Observed endpoint targets aligned to chronological sensor windows."""
from dataclasses import dataclass

import numpy as np

from ._inputs import _as_runs, sensor_runs


@dataclass(frozen=True)
class SurvivalTarget:
    """One asset's observed durations and event status at each landmark.

    Use a scalar asset identifier and event indicator (1 failure, 0 censored).
    Landmark and duration are aligned vectors in the same time units. Every
    pair must sum to the same observed endpoint for this trajectory.

    Parameters
    ----------
    asset_id : str or int
        Stable asset identifier used to check partition boundaries.
    landmark : numpy.ndarray
        Strictly increasing observation times, one per raw row or window.
    duration : numpy.ndarray
        Time from each landmark to the observed endpoint, in landmark units.
    event : int
        One for observed failure or zero for right censoring.
    """
    asset_id: object
    landmark: np.ndarray
    duration: np.ndarray
    event: int

    def __post_init__(self):
        if not isinstance(self.asset_id, (str, int, np.integer)):
            raise ValueError("asset_id must be a string or integer")
        if not np.isscalar(self.event) or self.event not in (0, 1):
            raise ValueError("event must be 1 for failure or 0 for right censoring")
        landmark = np.atleast_1d(np.asarray(self.landmark, dtype=np.float64)).copy()
        duration = np.atleast_1d(np.asarray(self.duration, dtype=np.float64)).copy()
        if (landmark.ndim != 1 or duration.shape != landmark.shape or not len(landmark)
                or not np.isfinite(landmark).all() or not np.isfinite(duration).all()
                or (landmark < 0).any() or (duration < 0).any()
                or not (np.diff(landmark) > 0).all()):
            raise ValueError("Supply finite nonnegative durations at strictly increasing landmarks")
        endpoint = landmark + duration
        tolerance = 8 * np.finfo(np.float64).eps * max(1, endpoint[0])
        if not np.isfinite(endpoint).all() or (np.abs(endpoint - endpoint[0]) > tolerance).any():
            raise ValueError("An asset must have one observed endpoint")
        landmark.setflags(write=False)
        duration.setflags(write=False)
        object.__setattr__(self, "landmark", landmark)
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "event", int(self.event))

    @classmethod
    def from_endpoint(cls, asset_id, landmark, endpoint, event):
        """Compute durations from an observed failure or last observed time.

        Parameters
        ----------
        asset_id : str or int
            Asset identifier.
        landmark : array-like
            Increasing observation times in the same units as endpoint.
        endpoint : float
            Time of failure or last confirmed observation.
        event : int
            One for failure or zero for right censoring.

        Returns
        -------
        SurvivalTarget
            Target whose residual durations are endpoint minus landmark.
        """
        landmark = np.asarray(landmark, dtype=np.float64)
        if not np.isscalar(endpoint):
            raise ValueError("Supply one observed endpoint")
        return cls(asset_id, landmark, endpoint - landmark, event)

    @staticmethod
    def survival_split(features, targets, window_size, landmark=None, terminal=False):
        """Align observed survival outcomes with fitted sensor windows.

        Parameters
        ----------
        features : array-like or sequence of arrays
            Chronological sensor rows or prepared (windows, time, channels) arrays.
        targets : SurvivalTarget or sequence of SurvivalTarget
            One observed outcome per trajectory with landmarks aligned to rows or windows.
        window_size : int or None
            Width for forming windows from raw trajectories.
        landmark : float or None, optional
            Retain the window that ends at this observation time for each asset.
        terminal : bool, optional
            Retain only the final eligible window per asset.

        Returns
        -------
        dict
            Aligned windows, landmarks, residual durations, event indicators,
            asset identifiers and per-window weights with mean one.
        """
        features = list(_as_runs(features))
        runs = sensor_runs(features, window_size)
        if isinstance(targets, SurvivalTarget):
            targets = [targets]
        targets = list(targets)
        if len(targets) != len(runs) or not all(isinstance(y, SurvivalTarget) for y in targets):
            raise ValueError("Supply one SurvivalTarget per trajectory")
        assets = [y.asset_id for y in targets]
        if len(set(assets)) != len(assets):
            raise ValueError("Each asset must occur once per split")
        x, times, durations, events, ids, weights = [], [], [], [], [], []
        for raw, run, y in zip(features, runs, targets):
            start = run.shape[1] - 1 if np.ndim(raw) == 2 and len(y.landmark) == len(raw) else 0
            t, d = y.landmark[start:], y.duration[start:]
            if len(t) == len(run):
                idx = np.flatnonzero(t == landmark) if landmark is not None else np.arange(len(t))
                if terminal:
                    idx = idx[-1:]
                run, t, d = run[idx], t[idx], d[idx]
            elif terminal and len(t) == 1 and landmark is None:
                run = run[-1:]
            else:
                raise ValueError("Targets must align with raw rows or window endpoints")
            if not len(t):
                raise ValueError("Asset {!r} has no window at the requested landmark".format(y.asset_id))
            x.append(run)
            times.append(t)
            durations.append(d)
            events.append(np.full(len(t), y.event, dtype=np.int64))
            ids.extend([y.asset_id] * len(t))
            weights.append(np.full(len(t), 1.0 / len(t)))
        x = np.concatenate(x)
        if not np.isfinite(x).all():
            raise ValueError("Sensor windows must be finite")
        weight = np.concatenate(weights)
        return dict(x=x, landmark=np.concatenate(times), duration=np.concatenate(durations),
                    event=np.concatenate(events), asset_id=tuple(ids), weight=weight / weight.mean())

    @staticmethod
    def fixed_landmark(split):
        """Identify a cohort with one window per asset at a common landmark.

        Parameters
        ----------
        split : mapping
            Aligned asset identifiers and landmark times from survival_split.

        Returns
        -------
        float or None
            The common time, or None for a cohort lacking unique assets at one time.
        """
        time = split["landmark"]
        if len(set(split["asset_id"])) != len(time) or not (time == time[0]).all():
            return None
        return float(time[0])


survival_split = SurvivalTarget.survival_split
fixed_landmark = SurvivalTarget.fixed_landmark

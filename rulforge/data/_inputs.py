"""Normalize public array inputs while retaining trajectory boundaries."""
import numpy as np


class TrajectoryInputs:
    @staticmethod
    def _as_runs(features):
        return [features] if getattr(features, "ndim", None) in (2, 3) else features

    @staticmethod
    def sensor_runs(features, window_size=None):
        """Return chronological arrays of shape (windows, time, channels)."""
        arrays = [np.asarray(run, dtype=np.float32) for run in TrajectoryInputs._as_runs(features)]
        if not arrays:
            raise ValueError("Supply at least one sensor trajectory")
        if window_size is not None and (type(window_size) is not int or window_size < 1):
            raise ValueError("window_size must be a positive integer")
        result = []
        for run in arrays:
            if run.ndim == 2:
                size = window_size or 1
                if len(run) < size:
                    raise ValueError("Each raw trajectory must contain at least window_size observations")
                run = np.stack([run[start:start + size] for start in range(len(run) - size + 1)])
            if run.ndim != 3 or not all(run.shape):
                raise ValueError("Sensor runs must have shape (windows, time, channels) or (time, channels)")
            if result and run.shape[1:] != result[0].shape[1:]:
                raise ValueError("All windows must have the same time and channel dimensions")
            result.append(run)
        return result

    @staticmethod
    def censoring_masks(censored):
        """Accept a single mask or a list of masks in trajectory order."""
        if censored is None:
            return None
        if getattr(censored, "ndim", None) == 1 or (len(censored) and np.ndim(censored[0]) == 0):
            censored = [censored]
        return [np.asarray(mask) for mask in censored]

    @staticmethod
    def supervised_split(features, targets, window_size=None, *, terminal_only=False,
                         sequence_targets=False, censored=None):
        """Align RUL targets with the end of each raw trajectory window."""
        runs = TrajectoryInputs.sensor_runs(features, window_size)
        if targets is None:
            raise ValueError("This split requires observed RUL targets for its supervised stage")
        if len(runs) == 1:
            array = np.asarray(targets)
            single_matrix = (array.ndim == 2 and array.shape[0] == len(runs[0])
                             and (array.shape[1] == 1 or sequence_targets))
            if array.ndim <= 1 or single_matrix:
                targets = [array]
        if len(targets) != len(runs):
            raise ValueError("Supply one target array per trajectory")
        if censored is not None and len(censored) != len(runs):
            raise ValueError("Supply one censoring mask per trajectory")
        aligned = []
        for index, (run, raw, values) in enumerate(zip(runs, TrajectoryInputs._as_runs(features), targets)):
            values = np.asarray(values, dtype=np.float32)
            already_sequential = sequence_targets and values.ndim == 2 and values.shape[1] == run.shape[1]
            if not already_sequential:
                values = values.reshape(-1)
                if np.ndim(raw) == 2 and len(values) == len(raw):
                    if sequence_targets:
                        size = run.shape[1]
                        values = np.stack([values[start:start + size] for start in range(len(run))])
                    else:
                        values = values[(window_size or 1) - 1:]
            if len(values) != len(run) and (not terminal_only or len(values) != 1):
                raise ValueError("RUL targets must align with the sensor windows in each trajectory")
            if censored is not None:
                mask = censored[index]
                if mask.shape != (len(run),) or mask.dtype != np.bool_:
                    raise ValueError("Censoring masks must be Boolean with one value per window")
                missing = ~np.isfinite(values)
                masked = mask[:, None] if values.ndim == 2 else mask
                values = np.where(missing & masked, 0, values)
            if not np.isfinite(values).all():
                raise ValueError("Observed RUL targets must be finite")
            aligned.append(values)
        return runs, aligned


_as_runs = TrajectoryInputs._as_runs
sensor_runs = TrajectoryInputs.sensor_runs
censoring_masks = TrajectoryInputs.censoring_masks
supervised_split = TrajectoryInputs.supervised_split

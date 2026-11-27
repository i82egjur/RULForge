"""Pre-windowed, ordered trajectories supplied by the dataset readers."""
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass
class TrajectoryMetadata:
    """Optional IDs and per-window metadata, ordered like the sensor
    trajectories.

    Parameters
    ----------
    ids : Tuple or None
        One identifier per trajectory, in the same order as its sensor windows.
        Default is ``None``.
    timestamps : Tuple or None
        Elapsed times in dataset units for each window, grouped by trajectory.
        Default is ``None``.
    censored : Tuple or None
        Per-trajectory Boolean masks with one censoring flag per window.
        Default is ``None``.
    """

    ids: Optional[Tuple] = None
    timestamps: Optional[Tuple] = None
    censored: Optional[Tuple] = None

    def validate(self, features):
        """Check that metadata aligns with the supplied trajectory windows.

        Parameters
        ----------
        features : sequence of array-like
            Chronological trajectories of sensor windows with shape (windows, time,
            channels).
        """
        if self.ids is not None and len(self.ids) != len(features):
            raise ValueError("Provide one ID per trajectory")
        for name in ("timestamps", "censored"):
            values = getattr(self, name)
            if values is not None and (
                    len(values) != len(features) or any(
                        np.asarray(value).shape != (len(run),)
                        for run, value in zip(features, values))):
                raise ValueError("Provide one {} value per window in each trajectory".format(name))


@dataclass
class SensorPartitions:
    """Ordered train, validation and test pairs of window and RUL trajectories.

    Parameters
    ----------
    train : tuple
        Pair of feature trajectories and RUL trajectories. Each run contains
        windows with shape (windows, time, channels). Test runs can supply a
        single terminal target.
    validation : tuple
        Pair of feature trajectories and RUL trajectories. Each run contains
        windows with shape (windows, time, channels). Test runs can supply a
        single terminal target.
    test : tuple
        Pair of feature trajectories and RUL trajectories. Each run contains
        windows with shape (windows, time, channels). Test runs can supply a
        single terminal target.
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``. Default is
        ``None``.
    censored_proportion : float or None
        Fraction of eligible trajectories affected by censoring. None delegates
        to the preset. Default is ``None``.
    validation_labels_known : bool
        Use ground-truth validation RUL where the method can exploit it.
        Default is ``False``.
    validation_metadata : TrajectoryMetadata or None
        Optional metadata aligned with the corresponding split. Default is
        ``None``.
    test_metadata : TrajectoryMetadata or None
        Optional metadata aligned with the corresponding split. Default is
        ``None``.
    pretraining : sequence of array-like or None
        Unlabelled sensor trajectories for a modular reconstruction stage.
        Each array is shaped (windows, time, channels). Default is None.
    """

    train: tuple
    validation: tuple
    test: tuple
    dataset: Optional[str] = None
    censored_proportion: Optional[float] = None
    validation_labels_known: bool = False
    validation_metadata: Optional[TrajectoryMetadata] = None
    test_metadata: Optional[TrajectoryMetadata] = None
    pretraining: Optional[Sequence] = None

    def __post_init__(self):
        """Validate window, target and metadata alignment across the splits."""
        for index, (features, labels) in enumerate((self.train, self.validation, self.test)):
            if len(features) != len(labels):
                raise ValueError("Sensor and RUL trajectory counts differ")
            if any(len(run) != len(target) and (index != 2 or len(target) != 1)
                   for run, target in zip(features, labels)):
                raise ValueError("Window and RUL counts differ within a trajectory")
        for split, metadata in ((self.validation, self.validation_metadata), (self.test, self.test_metadata)):
            if metadata is not None:
                metadata.validate(split[0])

    def evaluation_metadata(self, observed, validation=False):
        """Align trajectory metadata with the observations returned by prediction.

        Parameters
        ----------
        observed : array-like
            Prediction targets in dataset units and in their reported order.
        validation : tuple
            Pair of feature trajectories and RUL trajectories. Each run contains
            windows with shape (windows, time, channels). Test runs can supply a
            single terminal target. Default is ``False``.

        Returns
        -------
        dict
            Aligned IDs and available times and censoring flags, or an empty
            mapping if alignment fails.
        """
        features, labels = self.validation if validation else self.test
        metadata = self.validation_metadata if validation else self.test_metadata
        targets = [np.asarray(target).reshape(-1) for target in labels]
        # Some readouts produce one output per trajectory. Others score every window.
        for terminal in (False, True):
            if not terminal and any(len(run) != len(target) for run, target in zip(features, targets)):
                continue
            rows = [target[-1:] for target in targets] if terminal else targets
            if not rows or sum(map(len, rows)) != len(observed) or not np.allclose(
                    np.concatenate(rows), observed, rtol=1e-5, atol=1e-5, equal_nan=True):
                continue
            ids = metadata.ids if metadata is not None and metadata.ids is not None else np.arange(len(rows))
            result = {"trajectory_ids": np.repeat(ids, list(map(len, rows)))}
            if metadata is not None:
                for name in ("timestamps", "censored"):
                    values = getattr(metadata, name)
                    if values is not None:
                        result[name] = np.concatenate([value[-1:] for value in values] if terminal else values)
            return result
        return {}


def complete_trajectories(features, labels):
    """Select trajectories with a final RUL of at most one.

    Parameters
    ----------
    features : sequence of array-like
        Chronological trajectories of sensor windows with shape (windows, time,
        channels).
    labels : array-like
        One temporal coordinate per observation, in a consistent time or RUL
        unit.

    Returns
    -------
    tuple of list
        Selected sensor trajectories and their aligned RUL vectors.
    """
    complete = [index for index, target in enumerate(labels) if np.asarray(target).reshape(-1)[-1] <= 1]
    if not complete:
        raise ValueError("At least one complete training trajectory is required")
    return [features[index] for index in complete], [labels[index] for index in complete]


def training_label_scale(labels):
    """Get the positive maximum RUL used to scale training labels.

    Parameters
    ----------
    labels : array-like
        One temporal coordinate per observation, in a consistent time or RUL
        unit.

    Returns
    -------
    float
        Positive maximum RUL across the supplied vectors, in dataset units.
    """
    scale = float(max(np.max(target) for target in labels))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("RUL scaling requires a positive finite training maximum")
    return scale

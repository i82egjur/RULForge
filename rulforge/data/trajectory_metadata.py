import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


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

        Returns
        -------
        None
            Raise ValueError if any supplied metadata is misaligned.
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

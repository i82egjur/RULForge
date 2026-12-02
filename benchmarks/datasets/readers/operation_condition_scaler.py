import copy
import numpy as np
from typing import List, Union, Tuple
from sklearn import preprocessing as scalers
from sklearn.base import BaseEstimator, TransformerMixin


Scaler = Union[
    scalers.StandardScaler,
    scalers.MinMaxScaler,
    scalers.MaxAbsScaler,
    scalers.RobustScaler,
]


class OperationConditionAwareScaler(BaseEstimator, TransformerMixin):
    """This scaler is an ensemble of multiple base scalers, e.g.

    [
    sklearn.preprocessing.MinMaxScaler][]. It takes an additional operation condition
    array while fitting and transforming that controls which base scaler is used. The
    operation condition corresponding to a sample is compared against the boundaries
    defined during construction of the scaler. If the condition lies between the
    first set of boundaries, the first base scaler is used, and so forth.
    If any condition does not fall between any boundaries, an exception will be
    raised and the boundaries should be adjusted.

    Parameters
    ----------
    base_scaler : Scaler
        The scaler that should be used for each condition.
    boundaries : List[Tuple[float, float]]
        The pairs that form the inclusive boundaries of each condition.
    """

    def __init__(
        self, base_scaler: Scaler, boundaries: List[Tuple[float, float]]
    ) -> None:
        """Initialize OperationConditionAwareScaler.

        Create a new scaler aware of operation conditions.

        Each pair in ``boundaries`` represents the lower and upper value of an
        inclusive interval. For each interval a copy of the ``base_scaler`` is
        maintained. If an operation condition value falls inside an interval,
        the corresponding scaler is used. The boundaries have to be mutually exclusive.

        Parameters
        ----------
        base_scaler : Scaler
            The scaler that should be used for each condition.
        boundaries : List[Tuple[float, float]]
            The pairs that form the inclusive boundaries of each condition.
        """
        self.base_scalers = [copy.deepcopy(base_scaler) for _ in boundaries]
        self.boundaries = boundaries

        self._check_boundaries_mutually_exclusive()

    def _check_boundaries_mutually_exclusive(self):
        b = sorted(self.boundaries, key=lambda x: x[0])
        exclusive = all(up < low for (_, up), (low, _) in zip(b[:-1], b[1:]))
        if not exclusive:
            raise ValueError(
                "Boundaries are not mutually exclusive. Be aware that "
                "the boundaries are inclusive, i.e. lower <= value <= upper."
            )

    @property
    def n_features_in_(self):
        """Number of expected input features."""
        return self.base_scalers[0].n_features_in_

    def partial_fit(
        self, features: np.ndarray, operation_conditions: np.ndarray
    ) -> "OperationConditionAwareScaler":
        """Fit the base scalers partially.

        This function calls ``partial_fit`` on each of the base scalers with the
        samples that fall into the corresponding condition boundaries. If any sample
        does not fall into one of the boundaries, an exception is raised.

        Parameters
        ----------
        features : np.ndarray
            The feature array to be scaled.
        operation_conditions : np.ndarray
            The condition values compared against the boundaries.

        Returns
        -------
        tuple
            The partially fitted scaler.
        """
        total = 0
        for i, (lower, upper) in enumerate(self.boundaries):
            idx = self._between(operation_conditions, lower, upper)
            if np.sum(idx):
                num_elem = np.sum(idx)  # guard against empty array
                self.base_scalers[i].partial_fit(features[idx])
                total += num_elem
        self._check_all_transformed(features, total, "fitted")

        return self

    def transform(
        self, features: np.ndarray, operation_conditions: np.ndarray
    ) -> np.ndarray:
        """Scale the features with the appropriate condition aware scaler.

        This function calls ``transform`` on each of the base scalers for the
        samples that fall into the corresponding condition boundaries. If any sample
        does not fall into one of the boundaries, an exception is raised.

        Parameters
        ----------
        features : np.ndarray
            The features to be scaled.
        operation_conditions : np.ndarray
            The condition values compared against the boundaries.

        Returns
        -------
        tuple
            The scaled features.
        """
        scaled = np.empty_like(features)
        total = 0
        for i, (lower, upper) in enumerate(self.boundaries):
            idx = self._between(operation_conditions, lower, upper)
            if np.sum(idx):  # guard against empty array
                num_elem = np.sum(idx)
                scaled[idx] = self.base_scalers[i].transform(features[idx])
                total += num_elem
        self._check_all_transformed(features, total, "scaled")

        return scaled

    def _check_all_transformed(self, features, total, activity):
        """Guard against unknown conditions"""
        diff = (len(features) - total)
        if diff:
            raise RuntimeError(
                f"{diff} samples had an unknown condition and could not be {activity}."
                "Please adjust the boundaries."
            )

    def _between(self, inputs: np.ndarray, lower: float, upper: float) -> np.ndarray:
        """Inclusive between."""
        return (lower <= inputs) & (inputs <= upper)

"""A module with functions for scaling RUL features."""

import copy
import pickle
import numpy as np
from typing import List, Optional, Union
from sklearn import preprocessing as scalers
from .operation_condition_scaler import OperationConditionAwareScaler, Scaler


_Scaler = (
    scalers.StandardScaler,
    scalers.MinMaxScaler,
    scalers.MaxAbsScaler,
    scalers.RobustScaler,
)
"""
Supported scalers:

* [sklearn.preprocessing.StandardScaler][]
* [sklearn.preprocessing.MinMaxScaler][]
* [sklearn.preprocessing.MaxAbsScaler][]
* [sklearn.preprocessing.RobustScaler][]
"""


class ReaderScaling:
    @staticmethod
    def fit_scaler(
        features: List[np.ndarray],
        scaler: Optional[Union[Scaler, OperationConditionAwareScaler]] = None,
        operation_conditions: Optional[List[np.ndarray]] = None,
    ) -> Union[Scaler, OperationConditionAwareScaler]:
        """Fit a given scaler to the RUL features.

        If the scaler is omitted,
        a StandardScaler will be created.

        If the scaler is an [OperationConditionAwareScaler][
        benchmarks.datasets.readers.scaling.OperationConditionAwareScaler] and
        ``operation_conditions`` are passed, the scaler will be fit aware of operation
        conditions.

        The scaler assumes that the last axis of the features are the channels. Only
        scalers unaware of operation conditions can be fit with windowed data.

        Parameters
        ----------
        features : List[np.ndarray]
            The RUL features.
        scaler : Union[Scaler, OperationConditionAwareScaler] or None
            The scaler to be fit. Defaults to a StandardScaler. Default is
            ``None``.
        operation_conditions : List[np.ndarray] or None
            The operation conditions for condition aware scaling. Default is
            ``None``.

        Returns
        -------
        object
            Fitted sensor scaler.
        """
        scaler = scaler or scalers.StandardScaler()
        if isinstance(scaler, Scaler.__args__):  # type: ignore[attr-defined]
            scaler = ReaderScaling._fit_scaler_naive(features, scaler)
        elif operation_conditions is not None and isinstance(
            scaler, OperationConditionAwareScaler
        ):
            scaler = ReaderScaling._fit_scaler_operation_condition_aware(
                features, scaler, operation_conditions
            )
        else:
            raise ValueError(
                "Unsupported combination of scaler type and operation conditions."
            )

        return scaler

    @staticmethod
    def _fit_scaler_naive(features: List[np.ndarray], scaler: Scaler) -> Scaler:
        for run in features:
            run = run.reshape(-1, run.shape[-1])
            scaler.partial_fit(run)

        return scaler

    @staticmethod
    def _fit_scaler_operation_condition_aware(
        features: List[np.ndarray],
        scaler: OperationConditionAwareScaler,
        operation_conditions: List[np.ndarray],
    ) -> OperationConditionAwareScaler:
        assert len(features[0].shape) == 2, "Condition aware scaling can't fit window data"
        for run, cond in zip(features, operation_conditions):
            scaler.partial_fit(run, cond)

        return scaler

    @staticmethod
    def save_scaler(scaler: Scaler, save_path: str) -> None:
        """Save a scaler to disk.

        Parameters
        ----------
        scaler : Scaler
            The scaler to be saved.
        save_path : str
            The path to save the scaler to.
        """
        with open(save_path, mode="wb") as f:
            pickle.dump(scaler, f)

    @staticmethod
    def load_scaler(save_path: str) -> Scaler:
        """Load a scaler from disk.

        Parameters
        ----------
        save_path : str
            The path the scaler was saved to.

        Returns
        -------
        object
            Deserialized fitted scaler.
        """
        with open(save_path, mode="rb") as f:
            scaler = pickle.load(f)

        return scaler

    @staticmethod
    def scale_features(
        features: List[np.ndarray],
        scaler: Union[Scaler, OperationConditionAwareScaler],
        operation_conditions: Optional[List[np.ndarray]] = None,
    ) -> List[np.ndarray]:
        """Scale the RUL features with a given scaler.

        The features can have a shape of ``[num_time_steps, channels]`` or `[num_windows,
        window_size, channels]`. The scaler needs to work on the channel dimension. If it
        was not fit with the right number of channels, a ``ValueError`` is thrown.

        If the scaler is operation condition aware, the ``operation_conditions`` argument
        needs to be passed. Windowed data cannot be fit this way.

        Parameters
        ----------
        features : List[np.ndarray]
            The RUL features to be scaled.
        scaler : Union[Scaler, OperationConditionAwareScaler]
            The already fitted scaler.
        operation_conditions : List[np.ndarray] or None
            The operation conditions for condition aware scaling. Default is
            ``None``.

        Returns
        -------
        tuple
            The scaled features.
        """
        if operation_conditions is None:
            features = ReaderScaling._scale_features_naive(features, scaler)
        else:
            features = ReaderScaling._scale_features_condition_aware(
                features, scaler, operation_conditions
            )

        return features

    @staticmethod
    def _scale_features_naive(
        features: List[np.ndarray], scaler: Scaler
    ) -> List[np.ndarray]:
        features = copy.copy(features)
        for i, run in enumerate(features):
            ReaderScaling._check_channels(run, scaler)
            if len(run.shape) == 3:
                features[i] = ReaderScaling._scale_windowed_features(run, scaler)
            else:
                features[i] = scaler.transform(run)

        return features

    @staticmethod
    def _scale_features_condition_aware(
        features: List[np.ndarray],
        scaler: OperationConditionAwareScaler,
        operation_conditions: List[np.ndarray],
    ) -> List[np.ndarray]:
        assert len(features[0].shape) == 2, "No condition aware scaling for window data"
        features = copy.copy(features)
        for i, (run, cond) in enumerate(zip(features, operation_conditions)):
            ReaderScaling._check_channels(run, scaler)
            features[i] = scaler.transform(run, cond)

        return features

    @staticmethod
    def _check_channels(
        run: np.ndarray, scaler: Union[Scaler, OperationConditionAwareScaler]
    ) -> None:
        if not run.shape[-1] == scaler.n_features_in_:
            raise ValueError(
                f"The scaler was fit on {scaler.n_features_in_} "
                f"channels but the features have {run.shape[1]} channels."
            )

    @staticmethod
    def _scale_windowed_features(features: np.ndarray, scaler: Scaler) -> np.ndarray:
        num_channels = features.shape[2]
        window_size = features.shape[1]
        features = features.reshape(-1, num_channels)
        features = scaler.transform(features)
        features = features.reshape(-1, window_size, num_channels)

        return features


fit_scaler = ReaderScaling.fit_scaler
save_scaler = ReaderScaling.save_scaler
load_scaler = ReaderScaling.load_scaler
scale_features = ReaderScaling.scale_features

"""Reader for milling-tool degradation trajectories."""

import os
import numpy as np
from typing import List, Tuple, Dict, Optional
from rulforge.data.trajectory_windows import TrajectoryWindows
from .targets import ReaderTargets
from .data_root import get_data_root
from .abstract import AbstractReader
from .milling_preparator import MillingPreparator, clean_df, load_milling


class MillingReader(AbstractReader):
    """Read degradation trajectories from the milling dataset.

    Parameters
    ----------
    window_size : int or None
        Positive number of time steps per sensor window, or the reader default
        where None is accepted. Default is ``None``.
    max_rul : int or None
        RUL scale or cap in dataset units, according to the component. Default
        is ``None``.
    percent_broken : float or None
        Fraction of degradation observed in truncated runs. Default is
        ``None``.
    percent_fail_runs : float or None
        Fraction of complete runs or their indices, according to the reader.
        Default is ``None``.
    truncate_val : bool
        Apply configured truncation to the validation split. Default is
        ``False``.
    run_split_dist : Dict[str, List[int]] or None
        Mapping from split names to ordered run identifiers. Default is
        ``None``.
    first_time_to_predict : List[int] or None
        First acquisition or time eligible for a prediction for the selected
        runs. Default is ``None``.
    norm_rul : bool
        Use the reader's normalized RUL convention. Default is ``False``.
    truncate_degraded_only : bool
        Apply truncation to the degrading segment only. Default is ``False``.
    """


    def __init__(
        self,
        window_size: Optional[int] = None,
        max_rul: Optional[int] = None,
        percent_broken: Optional[float] = None,
        percent_fail_runs: Optional[float] = None,
        truncate_val: bool = False,
        run_split_dist: Optional[Dict[str, List[int]]] = None,
        first_time_to_predict: Optional[List[int]] = None,
        norm_rul: bool = False,
        truncate_degraded_only: bool = False,
    ) -> None:

        """See the class documentation for initialization parameters."""
        self._MILLING_ROOT = os.path.join(get_data_root(), "MillingDataset")
        super().__init__(
            fd=0,  # Milling no tiene subdatasets fd
            window_size=window_size,
            max_rul=max_rul,
            percent_broken=percent_broken,
            percent_fail_runs=percent_fail_runs,
            truncate_val=truncate_val,
            truncate_degraded_only=truncate_degraded_only,
        )
        self.window_size = 150

        if (first_time_to_predict is not None) and (max_rul is not None):
            raise ValueError(
                "MillingReader no puede usar 'first_time_to_predict' y 'max_rul' a la vez."
            )

        self.first_time_to_predict = first_time_to_predict
        self.norm_rul = norm_rul
        # en milling: split fijo si no pasas run_split_dist
        self.run_split_dist = run_split_dist or  {"dev": list(range(1, 11)), "val": list(range(11, 13)), "test": list(range(13, 17))}
        self._validate_run_splits(self.run_split_dist)
        self._preparator = MillingPreparator(self._MILLING_ROOT, self.run_split_dist)

    @property
    def dataset_name(self) -> str:
        """Return the dataset name.

        Returns
        -------
        str
            Display name of the dataset.
        """
        return "milling"

    @property
    def fds(self) -> List[int]:
        """Return the sole milling subset identifier, zero.

        Returns
        -------
        sequence
            Supported subset identifiers.
        """
        return [0]

    def default_window_size(self, fd: int) -> int:
        # tamaño de ventana por defecto para milling
        """Return the default window length for the dataset subset.

        Parameters
        ----------
        fd : int
            Dataset subset or operating-condition identifier.

        Returns
        -------
        int
            Window length in time steps.
        """
        return 150


    def prepare_data(self) -> None:
        """Prepare splits from the locally available milling measurements."""
        self._preparator.prepare_split("dev")
        self._preparator.prepare_split("val")
        self._preparator.prepare_split("test")

    def load_complete_split(
        self, split: str, alias: str = ""
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load feature windows and targets before applying trajectory truncation.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        alias : str
            Optional split alias used by the reader. Default is ``''``.

        Returns
        -------
        tuple of list
            Per-run sensor windows and their aligned RUL arrays, in split order.
        """
        features, targets = self._preparator.load_runs(split)
        windows, targets = TrajectoryWindows.strided_target_windows(features, targets, self.window_size, 10)
        clip = None
        if self.first_time_to_predict is not None:
            clip = lambda values: self._clip_first_time_to_predict(values, split)
        return windows, ReaderTargets.adjust_run_targets(targets, self.max_rul, self.norm_rul, clip)

    def _clip_first_time_to_predict(self, targets, split):
        fttp = [
            self.first_time_to_predict[i - 1]
            for i in self._preparator.run_split_dist[split]
        ]
        targets = [np.minimum(t, len(t) - fttp) for t, fttp in zip(targets, fttp)]
        return targets

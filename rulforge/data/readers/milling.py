"""Reader for milling-tool degradation trajectories."""
import os
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

from rulforge.data import reader_utils as utils
from rulforge.data.readers import scaling
from rulforge.data.readers.data_root import get_data_root
from rulforge.data.readers.abstract import AbstractReader



def clean_df(df, fail_units_col):

    """Compute clean df.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabular sensor measurements and associated trajectory columns.
    fail_units_col : str
        Column identifying failure units.
    """
    return utils.filter_milling_measurements(df, 0.45, 5)

def load_milling() -> pd.DataFrame:
    """Load milling."""
    df = pd.read_csv(os.path.join(get_data_root(), "MillingDataset", "milling_formated.csv"), sep=",", index_col=0)
    fail_units_col = "case"
    df["Cycles"] = None

    for u in df[fail_units_col].unique():
        mask = df[fail_units_col] == u
        df.loc[mask, "Cycles"] = range(mask.sum())
        df.loc[mask, "RUL"] = range(mask.sum(), 0, -1)

    # quitamos columnas irrelevantes
    df = df[df.columns.drop(["run", "time", "VB", "DOC", "feed", "material"])]
        

    # Do not estimate outlier thresholds on the concatenation of development,
    # validation and test units. Missing values are repaired within each unit;
    # learned scaling is fitted later on the development split only.
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.groupby(fail_units_col, group_keys=False).apply(
        lambda unit: unit.interpolate().ffill().bfill()).reset_index(drop=True)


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
        windows, targets = utils.strided_target_windows(features, targets, self.window_size, 10)
        clip = None
        if self.first_time_to_predict is not None:
            clip = lambda values: self._clip_first_time_to_predict(values, split)
        return windows, utils.adjust_run_targets(targets, self.max_rul, self.norm_rul, clip)

    def _clip_first_time_to_predict(self, targets, split):
        fttp = [
            self.first_time_to_predict[i - 1]
            for i in self._preparator.run_split_dist[split]
        ]
        targets = [np.minimum(t, len(t) - fttp) for t, fttp in zip(targets, fttp)]
        return targets


class MillingPreparator:
    """Prepare milling splits and their scaled sensor values.

    Parameters
    ----------
    data_root : str
        Root directory containing dataset files or preparation outputs.
    run_split_dist : Dict[str, List[int]]
        Mapping from split names to ordered run identifiers.
    """

    def __init__(self, data_root: str, run_split_dist: Dict[str, List[int]]):
        """See the class documentation for initialization parameters."""
        self._data_root = data_root
        self.run_split_dist = run_split_dist

    def prepare_split(self, split: str) -> None:
        """Prepare the requested partition for loading.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        if not os.path.exists(self._get_scaler_path()):
            if split != "dev":
                raise RuntimeError("The milling scaler must be fitted on the dev split first")
            features, _ = self.load_runs(split)
            scaler = scaling.fit_scaler(features)
            scaling.save_scaler(scaler, self._get_scaler_path())
            self.scaler = scaler
        else:
            self.scaler = scaling.load_scaler(self._get_scaler_path())

    def load_runs(self, split: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load the runs assigned to the requested split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        df = load_milling()
        runs = []
        labels = []
        for unit in self.run_split_dist[split]:
            df_u = df[df["case"] == unit]
            y = np.asarray(range((df["case"] == unit).sum(), 0, -1))
            X = df_u.drop(columns=["RUL", "case", "Cycles"]).values
            runs.append(self.scaler.transform(X) if hasattr(self, "scaler") else X)
            labels.append(y)
        return runs, labels

    def _get_scaler_path(self) -> str:
        return os.path.join(self._data_root, "scaler_milling.pkl")

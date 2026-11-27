"""CNC milling reader for worn-tool trajectories."""
import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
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
    return utils.filter_milling_measurements(df, 0.2, 3, interpolate=True)
from sklearn.feature_selection import VarianceThreshold
def load_CNC_milling():
    """Load cnc milling."""
    PATH_CNC = os.path.join(get_data_root(), "CNC_milling", "")
    train_info = pd.read_csv(PATH_CNC + "train.csv")
    mask_worns = train_info["tool_condition"] == "worn"

    datasets = []
    i = 0
    for n in train_info.loc[mask_worns, "No"]:
        number_name = str(n) if len(str(n)) == 2 else "0" + str(n)
        df = pd.read_csv(PATH_CNC + f"experiment_{number_name}.csv")
        df["UnitNumber"] = i
        i += 1
        df["Cycles"] = range(df.shape[0])
        df["RUL"] = range(df.shape[0], 0, -1)

        datasets.append(df)
    df = pd.concat(datasets, ignore_index=True)
    df = df.select_dtypes(include=["number"])

    columns = [c for c in df.columns if c not in ["UnitNumber", "Cycles", "RUL"]]

    selector = VarianceThreshold(threshold=0.5)
    x = selector.fit_transform(df[columns])
    selected_cols = [col for col, keep in zip(columns, selector.get_support()) if keep]
    df_selected = pd.DataFrame(x, columns=selected_cols)



    del datasets
    return df


class CNCMillingReader(AbstractReader):
    """Read worn-tool trajectories from the CNC milling dataset.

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
        self.window_size = 150

        self._CNCMILLING_ROOT = os.path.join(get_data_root(), "CNC_milling", "")
        super().__init__(
            fd=0,
            window_size=window_size,
            max_rul=max_rul,
            percent_broken=percent_broken,
            percent_fail_runs=percent_fail_runs,
            truncate_val=truncate_val,
            truncate_degraded_only=truncate_degraded_only,
        )

        if (first_time_to_predict is not None) and (max_rul is not None):
            raise ValueError(
                "CNCMillingReader no puede usar 'first_time_to_predict' y 'max_rul' a la vez."
            )

        self.first_time_to_predict = first_time_to_predict
        self.norm_rul = norm_rul
        self.run_split_dist = run_split_dist or {
            "dev": [0, 1, 2, 3, 4, 5],  # primeras 9
            "val": [6, 7],                      # 2 para validación
            "test": [8,9],        # 5 para test
        }

        self._preparator = CNCMillingPreparator(self._CNCMILLING_ROOT, self.run_split_dist)

    @property
    def dataset_name(self) -> str:
        """Return the dataset name.

        Returns
        -------
        str
            Display name of the dataset.
        """
        return "cnc_milling"

    @property
    def fds(self) -> List[int]:
        """Return the available sub-dataset identifiers.

        Returns
        -------
        sequence
            Supported subset identifiers.
        """
        return [0]

    def prepare_data(self) -> None:
        """Prepare the files required to load dataset splits."""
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
        windows, targets = utils.strided_target_windows(features, targets, self.window_size, 100)
        clip = None
        if self.first_time_to_predict is not None:
            clip = lambda values: self._clip_first_time_to_predict(values, split)
        return windows, utils.adjust_run_targets(targets, self.max_rul, self.norm_rul, clip)

    def _clip_first_time_to_predict(self, targets, split):
        fttp = [
            self.first_time_to_predict[i]
            for i in self._preparator.run_split_dist[split]
        ]
        targets = [np.minimum(t, len(t) - f) for t, f in zip(targets, fttp)]
        return targets

    def default_window_size(self, fd: int) -> int:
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
        return self.window_size if self.window_size is not None else 50


class CNCMillingPreparator:
    """Prepare and scale the requested CNC milling splits.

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
                raise RuntimeError("The CNC milling scaler must be fitted on the dev split first")
            df = load_CNC_milling()
            features = [df[df["UnitNumber"] == unit]
                        .drop(columns=["RUL", "UnitNumber", "Cycles"]).values
                        for unit in self.run_split_dist[split]]
            scaler = scaling.fit_scaler(features)
            self.scaler = scaler
            scaling.save_scaler(scaler, self._get_scaler_path())
        else:
            self.scaler = scaling.load_scaler(self._get_scaler_path())

    def load_runs(self, split: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load the runs assigned to the requested split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        df = load_CNC_milling()

        runs = []
        labels = []
        for unit in self.run_split_dist[split]:
            df_u = df[df["UnitNumber"] == unit]
            y = df_u["RUL"].values
            X = df_u.drop(columns=["RUL", "UnitNumber", "Cycles"]).values

            runs.append(self.scaler.transform(X))
            labels.append(y)
        return runs, labels

    def _get_scaler_path(self) -> str:
        return os.path.join(self._data_root, "scaler_cnc_milling.pkl")

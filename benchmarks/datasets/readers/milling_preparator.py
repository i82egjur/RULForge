import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from .milling_measurements import MillingMeasurements
from .scaling import ReaderScaling
from .data_root import get_data_root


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
            scaler = ReaderScaling.fit_scaler(features)
            ReaderScaling.save_scaler(scaler, self._get_scaler_path())
            self.scaler = scaler
        else:
            self.scaler = ReaderScaling.load_scaler(self._get_scaler_path())

    def load_runs(self, split: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load the runs assigned to the requested split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        df = MillingPreparator.load_milling()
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
        development = "-".join(map(str, self.run_split_dist["dev"]))
        return os.path.join(self._data_root, f"scaler_milling_dev_{development}.pkl")

    @staticmethod
    def clean_df(df, fail_units_col):

        """Compute clean df.

        Parameters
        ----------
        df : pandas.DataFrame
            Tabular sensor measurements and associated trajectory columns.
        fail_units_col : str
            Column identifying failure units.
        """
        return MillingMeasurements.filter_milling_measurements(df, 0.45, 5)

    @staticmethod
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


clean_df = MillingPreparator.clean_df
load_milling = MillingPreparator.load_milling

import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
from .milling_measurements import MillingMeasurements
from .scaling import ReaderScaling
from .data_root import get_data_root
from sklearn.feature_selection import VarianceThreshold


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
            df = CNCMillingPreparator.load_CNC_milling()
            features = [df[df["UnitNumber"] == unit]
                        .drop(columns=["RUL", "UnitNumber", "Cycles"]).values
                        for unit in self.run_split_dist[split]]
            scaler = ReaderScaling.fit_scaler(features)
            self.scaler = scaler
            ReaderScaling.save_scaler(scaler, self._get_scaler_path())
        else:
            self.scaler = ReaderScaling.load_scaler(self._get_scaler_path())

    def load_runs(self, split: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load the runs assigned to the requested split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        df = CNCMillingPreparator.load_CNC_milling()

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

    @staticmethod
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


clean_df = MillingMeasurements.clean_cnc
load_CNC_milling = CNCMillingPreparator.load_CNC_milling

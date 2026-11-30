import os
import re
import tempfile
import warnings
import zipfile
import numpy as np
import sklearn.preprocessing as scalers
from typing import List, Tuple, Dict, Optional
from .download import DatasetDownload
from .run_files import RunFiles
from .scaling import ReaderScaling
from .saving import RunStorage


FEMTO_URL = "https://kr0k0tsch.de/rul-datasets/FEMTOBearingDataSet.zip"


class FemtoPreparator:
    """Prepare and scale per-bearing FEMTO acquisition arrays.

    Parameters
    ----------
    fd : int
        Dataset subset or operating-condition identifier.
    data_root : str
        Root directory containing dataset files or preparation outputs.
    run_split_dist : Dict[str, List[int]] or None
        Mapping from split names to ordered run identifiers. Default is
        ``None``.
    """
    DEFAULT_WINDOW_SIZE = 2560
    _SPLIT_FOLDERS = {
        "dev": "Learning_set",
        "val": "Learning_set",
        "test": "Full_Test_Set",
    }
    _DEFAULT_RUN_SPLIT_DIST = {
        1: {"dev": [1, 2], "val": [3], "test": [4, 5, 6, 7]},
        2: {"dev": [1, 2], "val": [3], "test": [4, 5, 6, 7]},
        3: {"dev": [1], "val": [2], "test": [3]},
    }

    def __init__(
        self,
        fd: int,
        data_root: str,
        run_split_dist: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        """See the class documentation for initialization parameters."""
        self.fd = fd
        self._data_root = data_root
        self.run_split_dist = run_split_dist or self._DEFAULT_RUN_SPLIT_DIST[self.fd]

    def prepare_split(self, split: str) -> None:
        """Prepare the requested partition for loading.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        if not self._split_already_prepared(split):
            warnings.warn(f"First time use. Pre-process {split} split of FD{self.fd}.")
            runs = self._load_raw_runs(split)
            self._save_efficient(split, runs)
        if split == "dev" and not os.path.exists(self._get_scaler_path()):
            features, _ = self.load_runs(split)
            scaler = ReaderScaling.fit_scaler(features)
            ReaderScaling.save_scaler(scaler, self._get_scaler_path())

    def _split_already_prepared(self, split: str) -> bool:
        run_idx_in_split = self._DEFAULT_RUN_SPLIT_DIST[self.fd][split][0]
        run_file_path = self._get_run_file_path(split, run_idx_in_split)
        already_prepared = RunStorage.exists(run_file_path)

        return already_prepared

    def load_runs(self, split: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load the runs assigned to the requested split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        self._validate_split(split)
        run_idx = self.run_split_dist[split]
        run_paths = [self._get_run_file_path(split, idx) for idx in run_idx]
        features, targets = RunStorage.load_multiple(run_paths)


        return features, targets

    def load_scaler(self) -> scalers.StandardScaler:
        """Load the fitted sensor scaler.

        Returns
        -------
        object
            Deserialized fitted scaler.
        """
        return ReaderScaling.load_scaler(self._get_scaler_path())

    def _load_raw_runs(self, split: str) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        file_paths = self._get_csv_file_paths(split)
        features = RunStorage.load_raw(file_paths, self.DEFAULT_WINDOW_SIZE, columns=[4, 5])
        targets = RunFiles.get_targets_from_file_paths(
            file_paths, self._timestep_from_file_path
        )
        runs = {idx: (features[idx], targets[idx]) for idx in features}

        return runs

    def _get_csv_file_paths(self, split: str) -> Dict[int, List[str]]:
        split_path = self._get_split_folder(split)
        run_folders = self._get_run_folders(split_path)
        file_paths = {}
        for run_idx, run_folder in run_folders.items():
            run_path = os.path.join(split_path, run_folder)
            feature_files = RunFiles.get_files_in_path(
                run_path, lambda f: f.startswith("acc")
            )
            file_paths[run_idx] = feature_files

        return file_paths

    @staticmethod
    def _timestep_from_file_path(file_path: str) -> int:
        file_name = os.path.basename(file_path)
        time_step = int(file_name[4:9])

        return time_step

    def _save_efficient(
        self, split: str, runs: Dict[int, Tuple[np.ndarray, np.ndarray]]
    ) -> None:
        for run_idx, (features, targets) in runs.items():
            RunStorage.save(self._get_run_file_path(split, run_idx), features, targets)

    def _validate_split(self, split: str) -> None:
        if split not in self._SPLIT_FOLDERS:
            raise ValueError(f"Unsupported split '{split}' supplied.")

    def _get_run_folders(self, split_path: str) -> Dict[int, str]:
        pattern = self._get_run_folder_pattern()
        content = sorted(os.listdir(split_path))
        run_folders = {int(f[-1]): f for f in content if pattern.match(f) is not None}

        return run_folders

    def _get_run_folder_pattern(self) -> re.Pattern:
        return re.compile(rf"Bearing{self.fd}_\d")

    def _get_scaler_path(self) -> str:
        file_name = f"scaler_{self.fd}_{self.run_split_dist['dev']}.pkl"
        file_path = os.path.join(self._data_root, file_name)

        return file_path

    def _get_run_file_path(self, split: str, run_idx: int) -> str:
        return os.path.join(self._data_root, f"run_{self.fd}_{run_idx}.npy")

    def _get_split_folder(self, split: str) -> str:
        return os.path.join(self._data_root, self._SPLIT_FOLDERS[split])

    @staticmethod
    def sliding_window_view(x, window_shape, axis=None):
        """Create a sliding-window array view on legacy NumPy.

        Parameters
        ----------
        x : torch.Tensor
            Floating-point input to this layer.
        window_shape : int or tuple of int
            Size of the sliding window along each selected axis.
        axis : int or tuple of int or None
            Axes to window. None windows every axis. Default is ``None``.
        """
        x = np.asarray(x)
        if axis is None:
            axis = tuple(range(x.ndim))
        elif isinstance(axis, int):
            axis = (axis,)

        if isinstance(window_shape, int):
            window_shape = (window_shape,) * len(axis)

        axis = tuple(a % x.ndim for a in axis)
        window_shape = tuple(window_shape)

        out_strides = x.strides + tuple(x.strides[a] for a in axis)

        out_shape = list(x.shape)
        for a, w in zip(axis, window_shape):
            if x.shape[a] < w:
                raise ValueError("El tamaño de la ventana es mayor que la dimensión del array.")
            out_shape[a] = x.shape[a] - w + 1
        out_shape = tuple(out_shape) + window_shape

        return np.lib.stride_tricks.as_strided(x, shape=out_shape, strides=out_strides, writeable=False)

    @staticmethod
    def _download_femto(data_root: str) -> None:
        with tempfile.TemporaryDirectory() as tmp_path:
            print("Download FEMTO dataset")
            download_path = os.path.join(tmp_path, "FEMTO.zip")
            DatasetDownload.download_file(FEMTO_URL, download_path)
            print("Extract FEMTO dataset")
            with zipfile.ZipFile(download_path, mode="r") as f:
                f.extractall(data_root)


sliding_window_view = FemtoPreparator.sliding_window_view

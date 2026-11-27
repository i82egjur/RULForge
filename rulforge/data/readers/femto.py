"""The FEMTO (PRONOSTIA) Bearing dataset is a collection of run-to-failure
experiments on bearings. Three different operation conditions were used, resulting in
three sub-datasets. Sub-dataset 1 and 2 contain two training runs and five test runs,
while sub-dataset 3 contains only one test run. It was part of the 2012 IEEE
Prognostics Challenge. """

import os
import re
import tempfile
import warnings
import zipfile
from typing import List, Tuple, Union, Dict, Optional

import numpy as np
import sklearn.preprocessing as scalers  # type: ignore

from rulforge.data import reader_utils as utils
from rulforge.data.readers import scaling, saving
from rulforge.data.readers.data_root import get_data_root
from rulforge.data.readers.abstract import AbstractReader

FEMTO_URL = "https://kr0k0tsch.de/rul-datasets/FEMTOBearingDataSet.zip"

import numpy as np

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


class FemtoReader(AbstractReader):
    """This reader represents the FEMTO (PRONOSTIA) Bearing dataset.

    Each of its three
    sub-datasets contains a training and a test split. By default, the reader
    constructs a validation split for sub-datasets 1 and 2 each by taking the first
    run of the test split. For sub-dataset 3, the second training run is used for
    validation because only one test run is available. The remaining training data is
    denoted as the development split. This run to split assignment can be overridden
    by setting ``run_split_dist``.

    The features contain windows with three channels. Only the two acceleration
    channels are used because the test runs are missing the temperature channel.
    These features are standardized to zero mean and one standard deviation. The
    scaler is fitted on the development data.

    Parameters
    ----------
    fd : int
        Index of the selected sub-dataset.
    window_size : int or None
        Size of the sliding window. Defaults to 2560. Default is ``None``.
    max_rul : int or None
        Maximum RUL value of targets. Default is ``None``.
    percent_broken : float or None
        The maximum relative degradation per time series. Default is ``None``.
    percent_fail_runs : Union[float, List[int]] or None
        The percentage or index list of available time series. Default is
        ``None``.
    truncate_val : bool
        Truncate the validation data with ``percent_broken``, too. Default is
        ``False``.
    run_split_dist : Dict[str, List[int]] or None
        Dictionary that assigns each run idx to each split. Default is
        ``None``.
    first_time_to_predict : List[int] or None
        The time step for each time series before which RUL is constant.
        Default is ``None``.
    norm_rul : bool
        Normalize RUL between zero and one. Default is ``False``.
    truncate_degraded_only : bool
        Only truncate the degraded part of the data (< max RUL). Default is
        ``False``.

    Examples
    --------
    Default splits:
    >>> from rulforge.data import readers
    >>> fd1 = readers.FemtoReader(fd=1)
    >>> fd1.prepare_data()
    >>> features, labels = fd1.load_split("dev")
    >>> features[0].shape
    (2803, 2560, 2)

    Custom splits:
    >>> from rulforge.data import readers
    >>> splits = {"dev": [5], "val": [4], "test": [3]}
    >>> fd1 = readers.FemtoReader(fd=1, run_split_dist=splits)
    >>> fd1.prepare_data()
    >>> features, labels = fd1.load_split("dev")
    >>> features[0].shape
    (2463, 2560, 2)

    Set first-time-to-predict:
    >>> from rulforge.data import readers
    >>> fttp = [10, 20, 30, 40, 50]
    >>> fd1 = readers.FemtoReader(fd=1, first_time_to_predict=fttp)
    >>> fd1.prepare_data()
    >>> features, labels = fd1.load_split("dev")
    >>> labels[0][:15]
    array([2793., 2793., 2793., 2793., 2793., 2793., 2793., 2793., 2793.,
           2793., 2793., 2792., 2791., 2790., 2789.])
    """

    _NUM_TRAIN_RUNS: Dict[int, int] = {1: 2, 2: 2, 3: 2}

    def __init__(
        self,
        fd: int,
        window_size: Optional[int] = None,
        max_rul: Optional[int] = None,
        percent_broken: Optional[float] = None,
        percent_fail_runs: Optional[Union[float, List[int]]] = None,
        truncate_val: bool = False,
        run_split_dist: Optional[Dict[str, List[int]]] = None,
        first_time_to_predict: Optional[List[int]] = None,
        norm_rul: bool = False,
        truncate_degraded_only: bool = False,
    ) -> None:
        """Initialize FemtoReader.

        Create a new FEMTO reader for one of the sub-datasets. By default, the RUL
        values are not capped. The default window size is 2560.

         Use ``first_time_to_predict`` to set an individual RUL inflection point for
        each run. It should be a list with an integer index for each run. The index
        is the time step after which RUL declines. Before the time step it stays
        constant. The ``norm_rul`` argument can then be used to scale the RUL of each
        run between zero and one.

        For more information about using readers refer to the :obj:`rulforge.data.readers` module page.

        Parameters
        ----------
        fd : int
            Index of the selected sub-dataset.
        window_size : int or None
            Size of the sliding window. Defaults to 2560. Default is ``None``.
        max_rul : int or None
            Maximum RUL value of targets. Default is ``None``.
        percent_broken : float or None
            The maximum relative degradation per time series. Default is ``None``.
        percent_fail_runs : Union[float, List[int]] or None
            The percentage or index list of available time series. Default is
            ``None``.
        truncate_val : bool
            Truncate the validation data with ``percent_broken``, too. Default is
            ``False``.
        run_split_dist : Dict[str, List[int]] or None
            Dictionary that assigns each run idx to each split. Default is
            ``None``.
        first_time_to_predict : List[int] or None
            The time step for each time series before which RUL is constant.
            Default is ``None``.
        norm_rul : bool
            Normalize RUL between zero and one. Default is ``False``.
        truncate_degraded_only : bool
            Only truncate the degraded part of the data (< max RUL). Default is
            ``False``.
        """
        self._FEMTO_ROOT = os.path.join(get_data_root(), "FEMTOBearingDataSet")
        super().__init__(
            fd,
            window_size,
            max_rul,
            percent_broken,
            percent_fail_runs,
            truncate_val,
            truncate_degraded_only,
        )

        if (first_time_to_predict is not None) and (max_rul is not None):
            raise ValueError(
                "FemtoReader cannot use 'first_time_to_predict' "
                "and 'max_rul' in conjunction."
            )

        self.run_split_dist = run_split_dist
        self.first_time_to_predict = first_time_to_predict
        self.norm_rul = norm_rul

        self._preparator = FemtoPreparator(
            self.fd, self._FEMTO_ROOT, self.run_split_dist
        )

    @property
    def hparams(self):
        """Return the settings used to initialize this reader.

        Returns
        -------
        dict
            Reader options and subset identifier.
        """
        hparams = super().hparams
        hparams.update(
            {
                "first_time_to_predict": self.first_time_to_predict,
                "norm_rul": self.norm_rul,
                "run_split_dist": self.run_split_dist,
            }
        )

        return hparams

    @property
    def dataset_name(self) -> str:
        """Return the dataset name.

        Returns
        -------
        str
            Display name of the dataset.
        """
        return "femto"

    @property
    def fds(self) -> List[int]:
        """Indices of available sub-datasets.

        Returns
        -------
        sequence
            Supported subset identifiers.
        """
        return list(self._NUM_TRAIN_RUNS)
    

    def prepare_data(self) -> None:
        """Prepare the FEMTO dataset.

        This function needs to be called before using the
        dataset and each custom split for the first time.

        The dataset is downloaded from a custom mirror and extracted into the data
        root directory. The whole dataset is converted from CSV files to NPY files to
        speed up loading it from disk. Afterwards, a scaler is fit on the development
        features. Previously completed steps are skipped.
        """
        if not os.path.exists(self._FEMTO_ROOT):
            _download_femto(get_data_root())
        self._preparator.prepare_split("dev")
        self._preparator.prepare_split("val")
        self._preparator.prepare_split("test")

    def load_complete_split(
        self, split: str, alias: str
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load scaled vibration windows and RULs for the selected FEMTO split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        alias : str
            Optional split alias used by the reader.

        Returns
        -------
        tuple of list
            Per-run sensor windows and their aligned RUL arrays, in split order.
        """
        features, targets = self._preparator.load_runs(split)

        #print(features[0].shape)
        #quit()
        #features = [f[:, -self.window_size :, :] for f in features]  # crop to window
        #from numpy.lib.stride_tricks import sliding_window_view

        #features = scaling.scale_features(features, self._preparator.load_scaler())

        all_windows = []
        all_targets = []

        for f, t in zip(features, targets):
            # f.shape == (n_cycles, n_samples, n_channels)
            # 2) Creo vistas deslizantes por el eje 1 (tiempo)
            #    shape -> (n_cycles, n_windows, window_size, n_channels)
            windows = sliding_window_view(f, window_shape=self.window_size, axis=1)
            self.step = 500
            # 3) Aplico el stride: me quedo sólo con cada `step` ventanas
            windows = windows[:, ::self.step, :, :]

            # 4) Aplano ciclo+ventanas en un solo eje:
            n_cycles, n_win, ws, nch = windows.shape
            windows = windows.reshape(n_cycles * n_win, ws, nch)

            windows = windows.transpose(0, 2, 1)

            all_windows.append(windows)

            # 5) Replico el target de cada ciclo para cada una de sus ventanas
            #    asumiendo t.shape == (n_cycles,)
            #    quedará (n_cycles * n_win,)
            targets_rep = np.repeat(t, n_win)
            all_targets.append(targets_rep)

        # 6) Concateno todo en dos arrays grandes
        #features = np.concatenate(all_windows, axis=0)
        #targets  = np.concatenate(all_targets, axis=0)
        #features = features.transpose(0, 2, 1)     

        features = all_windows
        targets = all_targets


        clip = None
        if self.first_time_to_predict is not None:
            clip = lambda values: self._clip_first_time_to_predict(values, split)
        return features, utils.adjust_run_targets(targets, self.max_rul, self.norm_rul, clip)

    def _clip_first_time_to_predict(self, targets, split):
        fttp = [
            self.first_time_to_predict[i - 1]
            for i in self._preparator.run_split_dist[split]
        ]
        targets = [np.minimum(t, len(t) - fttp) for t, fttp in zip(targets, fttp)]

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
        return FemtoPreparator.DEFAULT_WINDOW_SIZE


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
            scaler = scaling.fit_scaler(features)
            scaling.save_scaler(scaler, self._get_scaler_path())

    def _split_already_prepared(self, split: str) -> bool:
        run_idx_in_split = self._DEFAULT_RUN_SPLIT_DIST[self.fd][split][0]
        run_file_path = self._get_run_file_path(split, run_idx_in_split)
        already_prepared = saving.exists(run_file_path)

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
        features, targets = saving.load_multiple(run_paths)


        return features, targets

    def load_scaler(self) -> scalers.StandardScaler:
        """Load the fitted sensor scaler.

        Returns
        -------
        object
            Deserialized fitted scaler.
        """
        return scaling.load_scaler(self._get_scaler_path())

    def _load_raw_runs(self, split: str) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        file_paths = self._get_csv_file_paths(split)
        features = saving.load_raw(file_paths, self.DEFAULT_WINDOW_SIZE, columns=[4, 5])
        targets = utils.get_targets_from_file_paths(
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
            feature_files = utils.get_files_in_path(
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
            saving.save(self._get_run_file_path(split, run_idx), features, targets)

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


def _download_femto(data_root: str) -> None:
    with tempfile.TemporaryDirectory() as tmp_path:
        print("Download FEMTO dataset")
        download_path = os.path.join(tmp_path, "FEMTO.zip")
        utils.download_file(FEMTO_URL, download_path)
        print("Extract FEMTO dataset")
        with zipfile.ZipFile(download_path, mode="r") as f:
            f.extractall(data_root)

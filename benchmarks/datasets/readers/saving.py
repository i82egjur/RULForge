"""A module with functions for efficient saving and loading of RUL features and
targets.
"""

import os.path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm  # type: ignore


class RunStorage:
    @staticmethod
    def save(save_path: str, features: np.ndarray, *targets: np.ndarray) -> None:
        """Save features and targets of a run to .npy files.

        The arrays are saved to separate .npy files to enable memmap mode in case RAM is
        short. The files are saved as <save_path>_features.npy and
        <save_path>_targets.npy. To load the files, supply the same ``save_path`` to the
        :obj:`benchmarks.datasets.readers.saving.load` function. If the ``save_path`` does not have
        the .npy file extension .npy will be appended.

        Parameters
        ----------
        save_path : str
            The path including file name to save the arrays to.
        features : np.ndarray
            The feature array to save.
        *targets : np.ndarray
            The targets arrays to save.
        """
        feature_path = RunStorage._get_feature_path(save_path)
        np.save(feature_path, features, allow_pickle=False)

        if len(targets) == 1:
            # keeps backward compat for when only one target was allowed
            target_path = RunStorage._get_target_path(save_path, None)
            np.save(target_path, targets[0], allow_pickle=False)
        else:
            for i, target in enumerate(targets):
                target_path = RunStorage._get_target_path(save_path, i)
                np.save(target_path, target, allow_pickle=False)

    @staticmethod
    def load(save_path: str, memmap: bool = False) -> Tuple[np.ndarray, ...]:
        """Load features and targets of a run from .npy files.

        This method is used to restore runs that were saved with the :obj:`benchmarks.datasets.readers.saving.save` function. If the runs are too large for the RAM,
        ``memmap`` can be set to True to avoid reading them completely to memory. This
        results in slower processing, though.

        Parameters
        ----------
        save_path : str
            Path that was supplied to the :obj:`benchmarks.datasets.readers.saving.save`
            function.
        memmap : bool
            whether to use memmap to avoid loading the whole run into memory.
            Default is ``False``.

        Returns
        -------
        tuple of numpy.ndarray
            Feature array followed by the stored target arrays.
        """
        memmap_mode = "r" if memmap else None

        feature_path = RunStorage._get_feature_path(save_path)
        features = np.load(
            feature_path,
            mmap_mode=memmap_mode,
            allow_pickle=False,
        )

        if os.path.exists(RunStorage._get_target_path(save_path, None)):
            # keeps backward compat for when only one target was allowed
            target_path = RunStorage._get_target_path(save_path, None)
            targets = [
                np.load(
                    target_path,
                    mmap_mode=memmap_mode,
                    allow_pickle=False,
                )
            ]
        else:
            i = 0
            targets = []
            while os.path.exists(RunStorage._get_target_path(save_path, i)):
                target_path = RunStorage._get_target_path(save_path, i)
                targets.append(
                    np.load(
                        target_path,
                        mmap_mode=memmap_mode,
                        allow_pickle=False,
                    )
                )
                i += 1

        return (features,) + tuple(targets)

    @staticmethod
    def load_multiple(
        save_paths: List[str],
        memmap: bool = False
    ) -> Tuple[List[np.ndarray], ...]:
        """Load and group features and targets from multiple runs.

        Parameters
        ----------
        save_paths : List[str]
            The list of run files to load.
        memmap : bool
            See :obj:`benchmarks.datasets.readers.saving.load`. Default is ``False``.

        Returns
        -------
        tuple of list
            Features grouped in input file order, then one aligned list for each
            stored target.
        """
        if save_paths:
            runs = [RunStorage.load(save_path, memmap) for save_path in save_paths]

            grouped = [list(x) for x in zip(*runs)]
            features = grouped[0]
            targets = grouped[1:]
        else:
            features = []
            targets = [[]]

        return (features,) + tuple(targets)

    @staticmethod
    def exists(save_path: str) -> bool:
        """Return if the files resulting from a `save` call with `save_path` exist.

        Parameters
        ----------
        save_path : str
            the ``save_path`` the :obj:`benchmarks.datasets.readers.saving.save` function
            was called with.

        Returns
        -------
        tuple
            Whether the files exist
        """
        feature_exists = os.path.exists(RunStorage._get_feature_path(save_path))
        target_no_index_exists = os.path.exists(RunStorage._get_target_path(save_path, None))
        target_index_exists = os.path.exists(RunStorage._get_target_path(save_path, 0))

        return feature_exists and (target_no_index_exists or target_index_exists)

    @staticmethod
    def _get_feature_path(save_path: str) -> str:
        if save_path.endswith(".npy"):
            save_path = save_path[:-4]

        feature_path = "{}_features.npy".format(save_path)

        return feature_path

    @staticmethod
    def _get_target_path(save_path: str, target_index: Optional[int]) -> str:
        if save_path.endswith(".npy"):
            save_path = save_path[:-4]

        suffix = "" if target_index is None else "_{}".format(target_index)
        target_path = "{}_targets{}.npy".format(save_path, suffix)

        return target_path

    @staticmethod
    def load_raw(
        file_paths: Dict[int, List[str]],
        window_size: int,
        columns: List[int],
        skip_rows: int = 0,
    ) -> Dict[int, np.ndarray]:
        """Load raw.

        Parameters
        ----------
        file_paths : Dict[int, List[str]]
            Ordered input file paths for each unit.
        window_size : int
            Positive number of time steps per sensor window, or the reader default
            where None is accepted.
        columns : List[int]
            Raw sensor column indices to load.
        skip_rows : int
            Number of leading raw file rows to skip. Default is ``0``.
        """
        features = {}

        for run_idx, run_files in tqdm(file_paths.items(), desc="Runs"):
            run_features = np.empty((len(run_files), window_size, len(columns)))

            for i, file_path in enumerate(tqdm(run_files, desc="Files", leave=False)):
                run_features[i] = RunStorage._load_raw_features(file_path, skip_rows, columns)

            features[run_idx] = run_features

        return features

    @staticmethod
    def _load_raw_features(
        file_path: str,
        skip_rows: int,
        columns: List[int],
    ) -> np.ndarray:
        try:
            features = RunStorage._load_raw_unsafe(file_path, skip_rows)
        except ValueError:
            RunStorage._replace_delimiters(file_path)
            features = RunStorage._load_raw_unsafe(file_path, skip_rows)

        features = features[:, columns]

        return features

    @staticmethod
    def _load_raw_unsafe(file_path: str, skip_rows: int) -> np.ndarray:
        return np.loadtxt(file_path, skiprows=skip_rows, delimiter=",")

    @staticmethod
    def _replace_delimiters(file_path: str) -> None:
        with open(file_path, mode="r+t") as f:
            content = f.read()
            f.seek(0)
            content = content.replace(";", ",")
            f.write(content)
            f.truncate()


save = RunStorage.save
load = RunStorage.load
load_multiple = RunStorage.load_multiple
exists = RunStorage.exists
load_raw = RunStorage.load_raw

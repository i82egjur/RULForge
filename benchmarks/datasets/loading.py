"""Dataset readers and trajectory-level train/validation splitting."""
from importlib import import_module
import math
from typing import List, Optional, Tuple

import numpy as np

from benchmarks.datasets.configuration import dataset_reader_config, experiment_config, normalize_dataset
from rulforge.data import SensorPartitions


class PartitionLoader:
    @staticmethod
    def segment_series_xy(X, y, window_size, stride=1):
        """Yield growing sensor histories at each eligible endpoint for N-CMAPSS.

        Parameters
        ----------
        X : torch.Tensor
            Floating-point input to this layer.
        y : torch.Tensor
            Targets or conditioning values for the observations in the batch.
        window_size : int or None
            Positive number of time steps per sensor window, or the reader default
            where None is accepted.
        stride : int or sequence of int
            Step between successive windows or kernel positions. Default is ``1``.

        Returns
        -------
        tuple of list
            Growing sensor histories and matching targets grouped by input block.
        """
        histories, targets = [], []
        for features, labels in zip(X, y):
            _, length, _ = features.shape
            if labels.ndim == 1:
                labels = np.tile(labels[:, None], (1, length))
            windows, window_targets = [], []
            for run, run_labels in zip(features, labels):
                for end in range(window_size, length + 1, stride):
                    history, target = run[:end], run_labels[end - 1]
                    if not (np.isnan(history).any() or np.isnan(target)):
                        windows.append(history)
                        window_targets.append(target)
            histories.append(np.array(windows))
            targets.append(np.array(window_targets))
        return histories, targets

    @staticmethod
    def get_sliding_split(indices, seed_index):
        """Select a rotating validation fold from the given engine order.

        Parameters
        ----------
        indices : sequence of int
            Ordered unit indices.
        seed_index : int
            Index rotating the trajectory validation fold.

        Returns
        -------
        tuple of list
            Training and validation unit indices.
        """
        count = len(indices)
        if count < 2:
            raise ValueError("A rotating validation fold requires at least two trajectories")
        options = experiment_config()
        width = math.ceil(count * options["validation_fraction"]) if count > options["validation_fraction_threshold"] else 1
        start = (seed_index * width) % count
        validation = [indices[(start + index) % count] for index in range(width)]
        training = [index for index in indices if index not in validation]
        return training, validation

    @staticmethod
    def load_data(
        dataset_name: str, seed_index, *,
        fd001_train_only_scaling: Optional[bool] = None,
        window_size: Optional[int] = None,
        preserve_reader_split: bool = True,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray],
               List[np.ndarray], List[np.ndarray], float]:
        """Return train, validation and test windows and labels, then the historical
        RUL maximum.

        Parameters
        ----------
        dataset_name : str
            Dataset identifier used to choose a configured reader.
        seed_index : int
            Index rotating the trajectory validation fold.
        fd001_train_only_scaling : bool or None
            Use FD001 training-only scaling. None follows the shared experiment
            setting. Default is ``None``.
        window_size : int or None
            Positive override for the reader window length. None uses reader
            configuration. Default is ``None``.
        preserve_reader_split : bool
            Use the development and validation splits supplied by the reader.
            Default is ``True``. False replays the historical split protocol.

        Returns
        -------
        tuple
            Training, validation and test windows and RULs, then the learning-set
            historical RUL maximum.
        """
        key = normalize_dataset(dataset_name)

        config = dataset_reader_config(key)
        reader_name, reader_args = config["reader"], config["options"]
        if reader_name == "FemtoReader":
            from .femto import load_femto
            return load_femto(reader_args["fd"], validation_bearing=2 if preserve_reader_split else None)
        reader_class = getattr(import_module(".readers." + _READER_MODULES[reader_name], __package__),
                               reader_name)
        if window_size is not None:
            reader_args["window_size"] = window_size
        if fd001_train_only_scaling is None:
            fd001_train_only_scaling = experiment_config()["fd001_train_only_scaling"]
        reader = reader_class(**reader_args)

        train_only = fd001_train_only_scaling if key == "FD001" else preserve_reader_split
        if reader_name == "CmapssReader" and train_only:
            splits = reader.load_train_only_scaled_splits(
                lambda units: PartitionLoader.get_sliding_split(units, seed_index))
            historical_max = max(max(y) for y in splits[1] + splits[3])
            return (*splits, historical_max)

        reader.prepare_data()
        x_dev, y_dev = reader.load_split("dev")
        x_val, y_val = reader.load_split("val")

        max_historic = max(max(y) for y in y_dev + y_val)
        if not preserve_reader_split:
            x_all, y_all = x_dev + x_val, y_dev + y_val
            train_indices, val_indices = PartitionLoader.get_sliding_split(range(len(x_all)), seed_index)
            x_dev, y_dev = [x_all[i] for i in train_indices], [y_all[i] for i in train_indices]
            x_val, y_val = [x_all[i] for i in val_indices], [y_all[i] for i in val_indices]

        x_test, y_test = reader.load_split("test")
        if key.startswith("NCMAPSS"):
            x_dev, y_dev = PartitionLoader.segment_series_xy(x_dev, y_dev, reader_args["window_size"])
            x_val, y_val = PartitionLoader.segment_series_xy(x_val, y_val, reader_args["window_size"])
        return list(x_dev), list(y_dev), list(x_val), list(y_val), list(x_test), list(y_test), max_historic

    @staticmethod
    def load_partitions(dataset: str, seed: int = 0, *, graph_windows: bool = False,
                        test_history: bool = False) -> SensorPartitions:
        """Load standard dataset splits with feature scaling fitted on training
        trajectories.

        Parameters
        ----------
        dataset : str
            Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.
        seed : int
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``0``.
        graph_windows : bool
            Request method-specific graph window geometry when configured by the
            reader. Default is ``False``.
        test_history : bool
            Keep the ordered test prefix for trajectory matching when available.
            Default is ``False``.

        Returns
        -------
        rulforge.data.SensorPartitions
            Ordered training, validation and test trajectory data.
        """
        name = normalize_dataset(dataset)
        settings = dataset_reader_config(name)
        is_femto = settings["reader"] == "FemtoReader"
        if is_femto:
            from .femto import load_femto

            data = load_femto(settings["options"]["fd"], test_history=test_history, validation_bearing=2)
        else:
            window = settings.get("graph_window_size") if graph_windows else None
            data = PartitionLoader.load_data(name, seed, window_size=window, preserve_reader_split=True,
                             fd001_train_only_scaling=True)
        return SensorPartitions(tuple(data[:2]), tuple(data[2:4]), tuple(data[4:6]),
                                name, validation_labels_known=is_femto, shared_validation_runs=False)


_READER_MODULES = {
    "CmapssReader": "cmapss",
    "NCmapssReader": "ncmapss",
    "XjtuSyReader": "xjtu_sy",
    "MillingReader": "milling",
    "CNCMillingReader": "cnc_milling",
    "MillingPHM": "milling_phm",
}


segment_series_xy = PartitionLoader.segment_series_xy
get_sliding_split = PartitionLoader.get_sliding_split
load_data = PartitionLoader.load_data
load_partitions = PartitionLoader.load_partitions

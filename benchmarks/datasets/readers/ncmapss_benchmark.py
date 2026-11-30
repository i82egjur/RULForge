"""Window-based N-CMAPSS partitions for the Basora et al. benchmark."""
from pathlib import Path

import h5py
import numpy as np
import torch

from rulforge.data import SensorPartitions
from rulforge.data.trajectory_metadata import TrajectoryMetadata
from .data_root import get_data_root
from .ncmapss import NCmapssReader


class NCmapssBenchmark:
    @staticmethod
    def _units(root, subset, decimation):
        cache = root / "DS{:02d}".format(subset)
        n_dev, n_test = NCmapssReader._NUM_ENTITIES[subset]
        if all((cache / ("{}_{}".format(index, name) + ".npy")).is_file()
               for index in range(n_dev + n_test) for name in ("features", "targets_0", "targets_1")):
            for split, limits in (("dev", range(n_dev)), ("test", range(n_dev, n_dev + n_test))):
                offset = 0
                for index in limits:
                    features, labels, auxiliary = (np.load(str(cache / ("{}_{}.npy".format(index, name))), mmap_mode="r")
                                                    for name in ("features", "targets_0", "targets_1"))
                    rows = slice((-offset) % decimation, None, decimation)
                    offset += len(features)
                    yield split, features[rows, :18], labels, auxiliary, rows
            return
        path = root / NCmapssReader._FILE_NAMES[subset]
        if not path.is_file():
            raise FileNotFoundError("N-CMAPSS DS{:02d} needs its original HDF5 or complete local unit cache".format(subset))
        with h5py.File(str(path), "r") as file:
            for split in ("dev", "test"):
                auxiliary = file["A_" + split][:]
                labels = file["Y_" + split][:]
                bounds = np.r_[0, np.flatnonzero(np.diff(auxiliary[:, 0])) + 1, len(auxiliary)]
                for start, stop in zip(bounds[:-1], bounds[1:]):
                    rows = slice((-int(start)) % decimation, None, decimation)
                    absolute = slice(start + rows.start, stop, decimation)
                    features = np.concatenate([file[key + "_" + split][absolute] for key in ("W", "X_s")], axis=1)
                    yield split, features, labels[start:stop], auxiliary[start:stop], rows

    @staticmethod
    def _window_starts(length, window, step):
        if length < window:
            return np.empty(0, dtype=np.int64)
        # Include the terminal window after stepping through the eligible starts.
        last = length - window
        return np.r_[np.arange(0, last, step, dtype=np.int64), last]

    @staticmethod
    def load_benchmark_partitions(dataset="NCMAPSS", subsets=(1, 2, 3, 4, 5), window_size=30,
                                  window_step=10, decimation=10, validation_fraction=.1,
                                  split_seed=0, max_windows_per_unit=0):
        """Load 18 physical and operating features in N-CMAPSS flight windows.

        Parameters
        ----------
        dataset : str, optional
            RULForge dataset identifier attached to the returned splits.
        subsets : sequence of int, optional
            N-CMAPSS subset IDs. The benchmark uses DS01 through DS05.
        window_size, window_step, decimation : int, optional
            Window length and stride in downsampled observations, and raw sampling
            stride before windowing.
        validation_fraction : float, optional
            Fraction randomly withheld from development windows.
        split_seed : int, optional
            Seed for the development-window permutation.
        max_windows_per_unit : int, optional
            Cap windows by taking evenly spaced indices for smoke tests. Zero
            loads all eligible windows.

        Returns
        -------
        SensorPartitions
            Standardized windows of shape (observations, time, 18), piecewise
            RUL in flight cycles, and validation/test unit IDs and cycle indices.

        Notes
        -----
        Healthy labels are capped at the last healthy RUL per unit. Window targets
        come from the endpoint. Standardization uses exact population moments for
        each position and channel on development-training windows.
        """
        if (not subsets or len(set(subsets)) != len(subsets) or
                any(i not in NCmapssReader._NUM_ENTITIES for i in subsets)):
            raise ValueError("Supply distinct supported N-CMAPSS subset IDs")
        if min(window_size, window_step, decimation) < 1 or max_windows_per_unit < 0:
            raise ValueError("Window geometry must be positive and the smoke limit nonnegative")
        if not 0 < validation_fraction < 1:
            raise ValueError("N-CMAPSS validation fraction must lie between zero and one")
        root = Path(get_data_root()) / "NCMAPSS"
        development, test = [], []
        for subset in subsets:
            for source, features, labels, auxiliary, decimated in NCmapssBenchmark._units(root, subset, decimation):
                starts = NCmapssBenchmark._window_starts(len(features), window_size, window_step)
                if not len(starts):
                    continue
                if max_windows_per_unit and len(starts) > max_windows_per_unit:
                    starts = starts[np.linspace(0, len(starts) - 1, max_windows_per_unit, dtype=int)]
                indices = starts[:, None] + np.arange(window_size)[None, :]
                caps = labels.reshape(-1)
                healthy = auxiliary[:, 3] == 1
                caps = caps[decimated].astype(np.float32, copy=True)
                if healthy.any():
                    caps[healthy[decimated]] = labels.reshape(-1)[healthy].min()
                endpoints = indices[:, -1]
                windows = np.asarray(features[indices], dtype=np.float32)
                unit = "DS{:02d}U{:02d}".format(subset, int(auxiliary[0, 0]))
                record = (windows, caps[endpoints], unit, auxiliary[decimated, 1][endpoints])
                (development if source == "dev" else test).append(record)

        count = sum(len(x) for x, _, _, _ in development)
        n_val = int(count * validation_fraction)
        if not n_val or not test:
            raise ValueError("N-CMAPSS benchmark needs development, validation and test windows")
        # PyTorch 1.0 cannot pass a generator to randperm. Preserve the caller's RNG.
        rng = torch.get_rng_state()
        try:
            torch.default_generator.manual_seed(split_seed)
            permutation = torch.randperm(count).numpy()
        finally:
            torch.set_rng_state(rng)
        validation_mask = np.zeros(count, dtype=bool)
        validation_mask[permutation[-n_val:]] = True
        training, validation = [], []
        offset = 0
        for x, y, unit, cycles in development:
            selected = validation_mask[offset:offset + len(x)]
            offset += len(x)
            for keep, split in ((~selected, training), (selected, validation)):
                if keep.any():
                    split.append((x[keep], y[keep], unit, cycles[keep]))
        del development
        n_train = count - n_val
        center = sum(x.sum(axis=0, dtype=np.float64) for x, _, _, _ in training) / n_train
        variance = sum(np.square(x - center).sum(axis=0) for x, _, _, _ in training) / n_train
        scale = np.where(variance > 0, np.sqrt(variance), 1.)
        center, scale = center.astype(np.float32), scale.astype(np.float32)

        def partition(records):
            for x, _, _, _ in records:
                x -= center
                x /= scale
            return ([r[0] for r in records], [r[1] for r in records])

        def metadata(records):
            return TrajectoryMetadata(tuple(r[2] for r in records), tuple(r[3] for r in records))

        return SensorPartitions(partition(training), partition(validation), partition(test), dataset,
                                validation_metadata=metadata(validation), test_metadata=metadata(test))


load_benchmark_partitions = NCmapssBenchmark.load_benchmark_partitions

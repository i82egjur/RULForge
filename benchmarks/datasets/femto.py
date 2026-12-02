"""Load the original FEMTO learning and challenge sets without changing data files."""
from pathlib import Path

import numpy as np

from benchmarks.datasets.readers.data_root import get_data_root
from benchmarks.datasets.readers.femto import FemtoReader
from benchmarks.datasets.readers.saving import load


# Official RULs in seconds at the terminal acquisition of each Test_set bearing.
FEMTO_SENSOR_ADJACENCY = ((1., 1.), (1., 1.))

_CHALLENGE_RUL_SECONDS = {
    1: {3: 5730, 4: 339, 5: 1610, 6: 1460, 7: 7570},
    2: {3: 7530, 4: 1390, 5: 3090, 6: 1290, 7: 580},
    3: {3: 820},
}


class FemtoLoader:
    @staticmethod
    def load_femto(condition=1, test_history=False, failure_validation=False, *, validation_bearing=None):
        """Load FEMTO learning runs and official test observations.

        Parameters
        ----------
        condition : int
            Dataset subset or operating-condition identifier. Default is ``1``.
        test_history : bool
            Load each official prefix instead of only its terminal acquisition.
            Default is ``False``.
        failure_validation : bool
            Use the final fifth of the second learning run for validation,
            preserving its failure endpoint. Default is ``False``.
        validation_bearing : int or None
            Hold out the entire learning bearing 1 or 2 for validation.
            None uses the historical within-bearing validation protocol.

        Returns
        -------
        tuple
            Training, validation and test windows and RULs, then the historical RUL
            maximum.

        Notes
        -----
        An acquisition has 2560 samples across two acceleration channels. Official
        terminal labels are divided by ten to use the dataset acquisition-period
        convention. Keep the full observed test prefix for similarity matching.
        """
        if validation_bearing not in (None, 1, 2):
            raise ValueError("validation_bearing must be 1 or 2")
        if validation_bearing is not None and failure_validation:
            raise ValueError("Choose an asset holdout or historical failure validation")
        reader = FemtoReader(fd=condition, window_size=2560)
        root = Path(get_data_root()) / "FEMTOBearingDataSet"
        train, train_targets, val, val_targets = [], [], [], []
        for bearing in (1, 2):
            # Read the reader's NPY format by memory map to avoid the writer and the
            # reader's optional conversion of the full test recordings.
            x, y = load(str(root / "run_{}_{}.npy".format(condition, bearing)), memmap=True)
            if x.shape != (len(y), reader.window_size, 2):
                raise ValueError("Unexpected FEMTO acquisition format: {}".format(x.shape))
            if validation_bearing is not None:
                features, targets = (val, val_targets) if bearing == validation_bearing else (train, train_targets)
                features.append(np.asarray(x, dtype=np.float32))
                targets.append(np.asarray(y, dtype=np.float32))
                continue
            count = max(1, len(x) // 5)
            if failure_validation and bearing == 2:
                training, validation = slice(None, -count), slice(-count, None)
            else:
                training, validation = slice(count, None), slice(None, count)
            val.append(np.asarray(x[validation], dtype=np.float32))
            val_targets.append(np.asarray(y[validation], dtype=np.float32))
            train.append(np.asarray(x[training], dtype=np.float32))
            train_targets.append(np.asarray(y[training], dtype=np.float32))

        test, test_targets = [], []
        for bearing, seconds in _CHALLENGE_RUL_SECONDS[condition].items():
            directory = root / "Test_set" / "Bearing{}_{}".format(condition, bearing)
            paths = sorted(directory.glob("acc_*.csv"))
            if not paths:
                raise FileNotFoundError("Official FEMTO test acquisitions are missing: {}".format(directory))

            def read(path):
                # Delimiters differ between source files. Read either format in place.
                with path.open() as stream:
                    delimiter = ";" if ";" in stream.readline() else ","
                signal = np.loadtxt(str(path), delimiter=delimiter, usecols=(4, 5), dtype=np.float32)
                if signal.shape != (reader.window_size, 2):
                    raise ValueError("Unexpected FEMTO test acquisition shape: {}".format(signal.shape))
                return signal

            if test_history:
                # Check the cached prefix against the actual challenge terminal window.
                cached, _ = load(str(root / "run_{}_{}.npy".format(condition, bearing)), memmap=True)
                end = int(paths[-1].stem.split("_")[1])
                if not np.array_equal(np.asarray(cached[end - 1], dtype=np.float32), read(paths[-1])):
                    raise ValueError("Cached FEMTO run does not match the official test prefix")
                test.append(np.asarray(cached[:end], dtype=np.float32))
            else:
                test.append(read(paths[-1])[None])
            test_targets.append(np.array([seconds / 10.], dtype=np.float64))
        return train, train_targets, val, val_targets, test, test_targets, max(y.max() for y in train_targets)


load_femto = FemtoLoader.load_femto

"""Trajectory datasets and horizon targets for Koopman reconstruction."""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from rulforge.data.windows import WindowDataset, normalized_windows
from .rvae import recurrent_training_runs


class HorizonDataset(Dataset):
    """Pairs chronological windows across a finite forecast horizon.

    Parameters
    ----------
    x : torch.Tensor
        list of n_failures arrays, each (n_sequences, window_size, n_features).
    y : torch.Tensor
        list of n_failures arrays, each (n_sequences, 1) — RUL per window.
    horizon : torch.Tensor or None
        number of future windows to include per sample.
    subsampling_step : object
        step size when indexing valid windows.
    max_rul : float or None
        RUL scale or cap in dataset units, according to the component.
    transform : object or None
        optional transform. Default is ``None``.
    """

    def __init__(self, x, y, horizon, subsampling_step, max_rul, transform=None):
        """See the class documentation for initialization parameters."""
        self.x = x
        self.y = y
        self.horizon = horizon
        self.ss = subsampling_step
        self.transform = transform
        self.ids = self._build_ids()
        self.max_rul = max_rul

    def _build_ids(self):
        """
        Build a flat index of (failure_idx, seq_idx) pairs.
        A valid starting sequence must have at least horizon+1 windows ahead.
        """
        ids = []
        for failure_idx, sequences in enumerate(self.x):
            n_sequences = len(sequences)
            valid_starts = range(0, n_sequences - self.horizon, self.ss)
            for seq_idx in valid_starts:

                ids.append((failure_idx, seq_idx))
        return ids

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.ids)

    def __getitem__(self, idx):
        """Return the item at the requested index.

        Parameters
        ----------
        idx : int
            Zero-based item index.

        Returns
        -------
        dict
            Consecutive sensor windows x0 through the forecast horizon, each shaped
            (time, features), and the next window's normalized RUL. A supplied
            transform can modify the dictionary.
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()

        failure_idx, seq_idx = self.ids[idx]

        sample = {}

        for n in range(self.horizon + 1):
            sample[f'x{n}'] = self.x[failure_idx][seq_idx + n]  # (ws, n_features)

        sample['RUL'] = self.y[failure_idx][seq_idx + 1]/self.max_rul  # next window's RUL

        if self.transform:
            sample = self.transform(sample)

        return sample

    @staticmethod
    def gen_dataloader(data, batch_size, horizon, max_rul, shuffle=True):
        """Compute gen dataloader.

        Parameters
        ----------
        data : object
            tuple (x, y) from format_data.
        batch_size : int
            Positive number of examples per batch.
        horizon : torch.Tensor or None
            Time horizon broadcast-compatible with the RUL vector. None uses the
            nonnegative detached point estimate.
        max_rul : float or None
            RUL scale or cap in dataset units, according to the component.
        shuffle : bool
            Randomize example order where the sampler supports it. Default is
            ``True``.
        """
        x, y = data
        dataset = HorizonDataset(
            x,
            y,
            horizon,
            1,
            max_rul
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
        return dataloader

    @staticmethod
    def preprocess_koopman(x_train, y_train, x_val, y_val, x_test, y_test,
                        batch_size: int = 128, seed: int = 42, unlabelled=()):
        """Prepare trajectory batches for Koopman fitting and inference.

        Parameters
        ----------
        x_train : sequence of array-like
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : sequence of array-like
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        x_val : sequence of array-like
            Chronological validation runs, one array of shape (windows, time,
            channels) per unit.
        y_val : sequence of array-like
            Per-run validation RUL vectors aligned with the windows, in dataset
            units.
        x_test : sequence of array-like
            Test runs in evaluation order, each containing windows of shape (time,
            channels).
        y_test : sequence of array-like
            Test RUL targets in dataset units, aligned to windows or terminal
            windows as required by the sampler.
        batch_size : int
            Positive number of examples per batch. Default is ``128``.
        seed : int
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``42``.
        """


        max_rul = np.max([np.max(y_i) for y_i in y_train])

        train = (x_train, y_train)
        val = (x_val, y_val)
        horizon = 5


        if len(unlabelled):
            # Only the reconstruction stream sees unlabelled windows.
            mixed = ([*x_train, *unlabelled], [*y_train, *(np.zeros(len(run)) for run in unlabelled)])
            train_dataloader = HorizonDataset.gen_dataloader(mixed, batch_size, horizon, max_rul)
            train_dataloader.labelled_reference = HorizonDataset.gen_dataloader(train, batch_size, horizon, max_rul)
        else:
            train_dataloader = HorizonDataset.gen_dataloader(train, batch_size, horizon, max_rul)
        train_dataloader.horizon = horizon
        valid_loader = HorizonDataset.gen_dataloader(val, batch_size, horizon, max_rul, shuffle=False)

        features, targets = recurrent_training_runs(x_train, y_train)
        max_rul = np.max([np.max(target) for target in targets])

        def dataset(x, y):
            windows, labels = normalized_windows(x, y, max_rul)
            return WindowDataset(windows.astype(np.float32), labels)

        train_ds = dataset(features, targets)
        val_ds = dataset(x_val, y_val)
        test_ds = dataset(x_test, y_test)
        test_ds.max_rul = max_rul

        return (train_dataloader, train_ds), (valid_loader, val_ds), test_ds, max_rul


gen_dataloader = HorizonDataset.gen_dataloader
preprocess_koopman = HorizonDataset.preprocess_koopman

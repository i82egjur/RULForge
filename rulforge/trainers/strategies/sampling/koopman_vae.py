"""Paired trajectory sampling for the stochastic Koopman model."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rulforge.data.windows import WindowDataset
from .rvae import replacement_training_loader, variational_windows


class KoopmanDataset(Dataset):
    """Dataset for koopman observations.

    Parameters
    ----------
    x : torch.Tensor
        Floating-point input to this layer.
    y : torch.Tensor
        Targets or conditioning values for the observations in the batch.
    censored : iterable or torch.Tensor
        Censored data stream or Boolean observation mask for the corresponding
        training operation.
    lengths : sequence of int
        Number of observed windows per trajectory.
    """
    def __init__(self, x, y, censored, lengths):

        """See the class documentation for initialization parameters."""
        x = np.asarray(x)

        if x.dtype == object:
            try:
                x = x.astype(np.float32)
            except (ValueError, TypeError):
                x = np.stack(x).astype(np.float32)

        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))        
        self.y = torch.tensor(y, dtype=torch.float32)
        self.censored = torch.tensor(censored, dtype=torch.long)

        assert len(self.x) == len(self.y) == len(self.censored)
        assert sum(lengths) == len(self.x)

        # Índices de pares consecutivos dentro de cada fallo
        indices = []
        start = 0

        for length in lengths:
            indices.extend(
                range(start, start + length - 1)
            )
            start += length

        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.indices)

    def __getitem__(self, i):

        """Return the item at the requested index.

        Parameters
        ----------
        i : int
            Zero-based item index.

        Returns
        -------
        tuple
            Two consecutive windows (time, channels), their normalized RUL scalars,
            and the censoring flag of the first window.
        """
        idx = self.indices[i]

        return (
            self.x[idx],
            self.x[idx + 1],
            self.y[idx],
            self.y[idx + 1],
            self.censored[idx]
        )


   
def preprocess_koopman(
    x_train, y_train, x_val, y_val, x_test, y_test, censored_prop=0.99,
                    batch_size: int = 128, seed: int = 42, exponential_smoothing=False, smoothing_span=40):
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
    censored_prop : float or None
        Fraction of eligible trajectories selected for censoring, normally in
        [0, 1]. Default is ``0.99``.
    batch_size : int
        Positive number of examples per batch. Default is ``128``.
    seed : int
        Random seed. Pass None where supported to leave global random state
        unchanged. Default is ``42``.
    exponential_smoothing : bool
        Apply exponential smoothing within each window before batching. Default
        is ``False``.
    smoothing_span : int
        Positive span for exponential input smoothing. Default is ``40``.
    """
    splits, censored, lengths, max_rul = variational_windows(
        (x_train, y_train), (x_val, y_val), (x_test, y_test),
        censored_prop, seed, exponential_smoothing, smoothing_span)
    train, validation, test = splits
    valid_ds = WindowDataset(np.asarray(validation[0], dtype=np.float32), validation[1])
    test_ds = WindowDataset(np.asarray(test[0], dtype=np.float32), test[1])
    train_ds = KoopmanDataset(*train, censored, lengths)
    return (replacement_training_loader(train_ds, batch_size),
            DataLoader(valid_ds, batch_size=batch_size, shuffle=False),
            DataLoader(test_ds, batch_size=len(test_ds), shuffle=False), max_rul)

"""Operations on pre-windowed run-to-failure data."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler


class WindowDataset(Dataset):
    """Float sensor windows with optional labels and eager or per-item
    conversion.

    Parameters
    ----------
    features : array-like
        Sensor windows of shape (observations, time, channels).
    targets : array-like or None
        One target per window, or None for unlabelled data. Default is
        ``None``.
    eager : bool
        Convert arrays to float32 tensors up front when true, otherwise convert
        on access. Default is ``True``.
    """

    def __init__(self, features, targets=None, *, eager=True):
        """See the class documentation for initialization parameters."""
        if targets is not None and len(features) != len(targets):
            raise ValueError("Window and RUL counts differ")
        self.x = self._float_tensor(features) if eager else features
        self.y = self._float_tensor(targets) if eager and targets is not None else targets
        self.eager = eager

    @staticmethod
    def _float_tensor(value):
        if torch.is_tensor(value):
            return value.detach().clone().float()
        return torch.tensor(value, dtype=torch.float32)

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.x)

    def __getitem__(self, index):
        """Return the item at the requested index.

        Parameters
        ----------
        index : int
            Zero-based item index.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Float32 sensor window, with its float32 target for labelled data.
        """
        window = self.x[index]
        if self.y is None:
            return window if self.eager else self._float_tensor(window)
        target = self.y[index]
        return (window, target) if self.eager else (self._float_tensor(window), self._float_tensor(target))

    @staticmethod
    def regression_loaders(train, validation, test, batch_size, *, eager=True, train_loader=None):
        """Build shuffled training and ordered validation and test window batches.

        Parameters
        ----------
        train : tuple or iterable
            Training split or batches for the operation.
        validation : bool
            Use validation data in place of test data when selecting a default
            loader.
        test : tuple
            Test window array and its aligned target array.
        batch_size : int
            Positive number of examples per batch.
        eager : bool
            Convert arrays to float32 tensors up front when true, otherwise convert
            on access. Default is ``True``.
        train_loader : iterable or None
            Training batches in the model's sampling format. Default is ``None``.

        Returns
        -------
        tuple of torch.utils.data.DataLoader
            Training, validation and test loaders in that order.
        """
        datasets = [WindowDataset(*partition, eager=eager) for partition in (train, validation, test)]
        training = (train_loader(datasets[0], batch_size) if train_loader is not None
                    else DataLoader(datasets[0], batch_size=batch_size, shuffle=True))
        return (training, DataLoader(datasets[1], batch_size=batch_size),
                DataLoader(datasets[2], batch_size=batch_size))

    @staticmethod
    def smooth_windows(runs, span):
        """Apply a normalized exponential moving average within each input window.

        Parameters
        ----------
        runs : sequence of numpy.ndarray
            Ordered arrays of shape (windows, time, channels), one per trajectory.
        span : int
            Positive span for exponential input smoothing.

        Returns
        -------
        numpy.ndarray
            Smoothed windows concatenated along the observation axis.
        """
        smoothed = []
        alpha = 2.0 / (1 + span)
        for windows in runs:
            length = windows.shape[1]
            weights = (1 - alpha) ** np.arange(length)
            cumulative_weights = np.cumsum(weights)
            result = np.zeros_like(windows)
            for step in range(length):
                weight = weights[step::-1, None]
                result[:, step] = (windows[:, :step + 1] * weight).sum(axis=1) / cumulative_weights[step]
            smoothed.append(result)
        return np.concatenate(smoothed, axis=0)

    @staticmethod
    def normalized_windows(features, labels, max_rul, *, exponential_smoothing=False, smoothing_span=40):
        """Flatten ordered trajectories and divide float32 targets by the supplied scale."""
        windows = (WindowDataset.smooth_windows(features, smoothing_span) if exponential_smoothing
                   else np.concatenate(features, axis=0))
        targets = np.concatenate(labels, axis=0).astype(np.float32) / max_rul
        return windows, targets


regression_loaders = WindowDataset.regression_loaders
smooth_windows = WindowDataset.smooth_windows
normalized_windows = WindowDataset.normalized_windows


def minimum_batch_loader(dataset, batch_size, shuffle=True, min_batches=30, num_workers=0):
    """Use replacement sampling when there are too few examples for an epoch."""
    min_samples = min_batches * batch_size
    sampler = (RandomSampler(dataset, replacement=True, num_samples=min_samples)
               if len(dataset) < min_samples else None)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      shuffle=shuffle if sampler is None else False, num_workers=num_workers, drop_last=True)

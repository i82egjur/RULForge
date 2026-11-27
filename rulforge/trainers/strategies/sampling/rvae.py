"""Window and censoring loaders for recurrent variational training."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from rulforge.data.windows import normalized_windows


def recurrent_training_runs(features, labels):
    """Select complete runs with the historical object-array conversion."""
    complete = [index for index in range(len(features)) if labels[index][-1] <= 1]
    return np.asarray(features, dtype=object)[complete], np.asarray(labels, dtype=object)[complete]


def variational_windows(train, validation, test, censored_prop, seed, smoothing, span):
    """Prepare scaled windows and mark all windows of each sampled training unit."""
    features, targets = recurrent_training_runs(*train)
    scale = np.max([np.max(target) for target in targets])
    splits = [normalized_windows(x, y, scale, exponential_smoothing=smoothing, smoothing_span=span)
              for x, y in ((features, targets), validation, test)]
    rng = np.random.RandomState(seed)
    lengths = [len(target) for target in targets]
    count = int(np.floor(len(lengths) * censored_prop))
    censored = np.zeros(len(lengths), dtype=np.int64)
    if count > 0:
        censored[rng.choice(len(lengths), size=count, replace=False)] = 1
    return splits, np.repeat(censored, lengths), lengths, scale


def replacement_training_loader(dataset, batch_size):
    """Draw with replacement for at least 30 batches, keeping full batches."""
    count = max(len(dataset), 30 * batch_size)
    sampler = RandomSampler(dataset, replacement=True, num_samples=count)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)


def preprocess_rvae(
    x_train, y_train, x_val, y_val, x_test, y_test, censored_prop=0.99,
                    batch_size: int = 128, seed: int = 42, exponential_smoothing=False, smoothing_span=40):
    """Prepare reconstruction, censored and labelled recurrent batches.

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
    splits, censored, _, max_rul = variational_windows(
        (x_train, y_train), (x_val, y_val), (x_test, y_test),
        censored_prop, seed, exponential_smoothing, smoothing_span)

    class CmapssDataSet(Dataset):
        def __init__(self, x, y, censored):
            x = np.stack(x).astype(np.float32)
            y = np.asarray(y, dtype=np.float32)
            censored = np.asarray(censored, dtype=np.int64)

            self.x = torch.from_numpy(x)
            self.y = torch.from_numpy(y)
            self.censored = torch.from_numpy(censored)

            assert len(self.x) == len(self.y) == len(self.censored)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return self.x[i], self.y[i], self.censored[i]

    train, validation, test = splits
    train_ds = CmapssDataSet(*train, censored)
    valid_ds = CmapssDataSet(*validation, np.zeros(len(validation[1]), dtype=np.int64))
    test_ds = CmapssDataSet(*test, np.zeros(len(test[1]), dtype=np.int64))
    return (replacement_training_loader(train_ds, batch_size),
            DataLoader(valid_ds, batch_size=batch_size, shuffle=False),
            DataLoader(test_ds, batch_size=len(test_ds), shuffle=False), max_rul)

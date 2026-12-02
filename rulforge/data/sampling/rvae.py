"""Window and censoring loaders for recurrent variational training."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from rulforge.data.partitions import complete_trajectories, training_label_scale
from rulforge.data.windows import normalized_windows


class CensoredWindowDataset(Dataset):
    """Windowed sensor inputs, scalar targets, and their censoring indicators."""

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

    @staticmethod
    def recurrent_training_runs(features, labels):
        """Select complete runs without combining their observation axes."""
        return complete_trajectories(features, labels)

    @staticmethod
    def variational_windows(train, validation, test, smoothing, span,
                            unlabelled=(), censored_masks=None):
        """Prepare scaled windows and mark all windows of each sampled training unit."""
        features, targets = train
        if censored_masks is None:
            flags = np.zeros(sum(map(len, targets)), dtype=np.bool_)
            scale = training_label_scale(targets)
        else:
            observed = [np.asarray(y)[~mask] for y, mask in zip(targets, censored_masks)]
            labelled = [y for y in observed if len(y)]
            if not labelled:
                raise ValueError("Supply at least one observed training RUL")
            flags = np.concatenate(censored_masks)
            scale = training_label_scale(labelled)
            targets = [np.where(mask.reshape((-1,) + (1,) * (np.ndim(y) - 1)), 0, y)
                       for y, mask in zip(targets, censored_masks)]
        lengths = list(map(len, targets))
        if len(unlabelled):
            unlabelled_lengths = [len(run) for run in unlabelled]
            features = [*features, *unlabelled]
            # Internal placeholders are masked out of the RUL objective.
            targets = [*targets, *(np.zeros(n) for n in unlabelled_lengths)]
            lengths.extend(unlabelled_lengths)
            flags = np.concatenate((flags, np.ones(sum(unlabelled_lengths), dtype=np.int64)))
        splits = [normalized_windows(x, y, scale, exponential_smoothing=smoothing, smoothing_span=span)
                  for x, y in ((features, targets), validation, test)]
        return splits, flags, lengths, scale

    @staticmethod
    def replacement_training_loader(dataset, batch_size):
        """Draw with replacement for at least 30 batches, keeping full batches."""
        count = max(len(dataset), 30 * batch_size)
        sampler = RandomSampler(dataset, replacement=True, num_samples=count)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)

    @staticmethod
    def preprocess_rvae(
        x_train, y_train, x_val, y_val, x_test, y_test,
        batch_size=128, exponential_smoothing=False, smoothing_span=40,
        unlabelled=(), censored_masks=None,
    ):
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
        batch_size : int
            Positive number of examples per batch. Default is ``128``.
        exponential_smoothing : bool
            Apply exponential smoothing within each window before batching. Default
            is ``False``.
        smoothing_span : int
            Positive span for exponential input smoothing. Default is ``40``.
        """
        splits, censored, _, max_rul = CensoredWindowDataset.variational_windows(
            (x_train, y_train), (x_val, y_val), (x_test, y_test),
            exponential_smoothing, smoothing_span, unlabelled, censored_masks)

        train, validation, test = splits
        train_ds = CensoredWindowDataset(*train, censored)
        valid_ds = CensoredWindowDataset(*validation, np.zeros(len(validation[1]), dtype=np.int64))
        test_ds = CensoredWindowDataset(*test, np.zeros(len(test[1]), dtype=np.int64))
        return (CensoredWindowDataset.replacement_training_loader(train_ds, batch_size),
                DataLoader(valid_ds, batch_size=batch_size, shuffle=False),
                DataLoader(test_ds, batch_size=len(test_ds), shuffle=False), max_rul)


recurrent_training_runs = CensoredWindowDataset.recurrent_training_runs
variational_windows = CensoredWindowDataset.variational_windows
replacement_training_loader = CensoredWindowDataset.replacement_training_loader
preprocess_rvae = CensoredWindowDataset.preprocess_rvae

"""Within-trajectory contrastive pairs and labelled RUL windows."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from rulforge.data.partitions import complete_trajectories
from rulforge.data.windows import regression_loaders


class ContrastiveDataset(Dataset):
    """Dataset for contrastive observations.

    Parameters
    ----------
    pairs : sequence
        Paired observations and their objective targets.
    """
    def __init__(self, pairs):
        """See the class documentation for initialization parameters."""
        self.pairs = pairs
    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.pairs)
    def __getitem__(self, idx):
        """Return the item at the requested index.

        Parameters
        ----------
        idx : int
            Zero-based item index.

        Returns
        -------
        tuple of torch.Tensor
            Two float32 windows (time, channels) and their float32 pair target.
        """
        xi, xj, d = self.pairs[idx]
        return torch.tensor(xi, dtype=torch.float32), \
               torch.tensor(xj, dtype=torch.float32), \
               torch.tensor(d,  dtype=torch.float32)

    @staticmethod
    def trajectory_pairs(windows, difference):
        """Sample a strided grid of chronological pairs from each trajectory.

        Parameters
        ----------
        windows : sequence of array-like
            One chronological sequence of windows per trajectory.
        difference : callable
            Computes the target for a pair of observation indices.
        """
        pairs = []
        for index, run in enumerate(windows):
            step = max(1, int(len(run) * 0.1))
            for left in range(0, len(run), step):
                for right in range(left + 1, len(run), step):
                    pairs.append((run[left], run[right], difference(index, left, right)))
        return pairs

    @staticmethod
    def create_contrastive_pairs(unlabeled_windows, max_rul, y):
        """Construct within-trajectory pairs for the contrastive dataset.

        Parameters
        ----------
        unlabeled_windows : iterable
            Data on the corresponding labelled or unlabelled training path.
        max_rul : float or None
            RUL scale or cap in dataset units, according to the component.
        y : torch.Tensor
            Targets or conditioning values for the observations in the batch.
        """
        return ContrastiveDataset.trajectory_pairs(unlabeled_windows, lambda run, left, right: y[run][left] - y[run][right])

    @staticmethod
    def make_loader(dataset, batch_size, shuffle=True, min_batches=30, num_workers=0):
        """Batch a dataset using replacement sampling when it is too short.

        Parameters
        ----------
        dataset : str or None
            Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.
        batch_size : int
            Positive number of examples per batch.
        shuffle : bool
            Randomize example order where the sampler supports it. Default is
            ``True``.
        min_batches : int
            Minimum number of batches targeted by replacement sampling. Default is
            ``30``.
        num_workers : int
            Nonnegative number of data-loading worker processes. Default is ``0``.
        """
        min_samples = min_batches * batch_size
        sampler = (RandomSampler(dataset, replacement=True, num_samples=min_samples)
                   if len(dataset) < min_samples else None)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle if sampler is None else False,
                          num_workers=num_workers, drop_last=True)

    @staticmethod
    def create_data_loaders(train_pairs, val_pairs, test_windows, test_ruls,
                            x_train, y_train, x_val, y_val, batch_size=64):
        """Package method-specific observations and targets in loaders.

        Parameters
        ----------
        train_pairs : sequence
            Paired observations and their objective targets.
        val_pairs : sequence
            Paired observations and their objective targets.
        test_windows : array-like
            Scored sensor windows of shape (windows, time, channels).
        test_ruls : array-like
            RUL targets aligned with the scored test windows.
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
        batch_size : int
            Positive number of examples per batch. Default is ``64``.
        """
        pairs = ContrastiveDataset.make_loader(ContrastiveDataset(train_pairs), batch_size)
        validation_pairs = DataLoader(ContrastiveDataset(val_pairs), batch_size=batch_size)
        train, validation, test = regression_loaders(
            (x_train, y_train), (x_val, y_val), (test_windows, test_ruls), batch_size, train_loader=ContrastiveDataset.make_loader)
        return (train, pairs), (validation, validation_pairs), test

    @staticmethod
    def contrastive_partitions(train, validation, test, batch_size, pair_builder, loader_builder, unlabelled=()):
        """Compute contrastive partitions.

        Parameters
        ----------
        train : tuple or iterable
            Training split or batches for the operation.
        validation : bool
            Use validation data in place of test data when selecting a default
            loader.
        test : tuple
            Test window trajectories and associated RUL vectors.
        batch_size : int
            Positive number of examples per batch.
        pair_builder : callable
            Constructs paired observations from trajectories and their labels.
        loader_builder : callable
            Packages the paired views and supervised slots into loaders.
        """
        x_train, y_train = train
        x_val, y_val = validation
        x_test, y_test = test
        scale = np.max([np.max(target) for target in y_train])
        complete_x, complete_y = complete_trajectories(x_train, y_train)
        supervised = np.concatenate(complete_x), np.concatenate(complete_y).flatten() / scale
        validation = np.concatenate(x_val), np.concatenate(y_val) / scale
        test = np.concatenate(x_test), np.concatenate(y_test) / scale
        train_pairs = pair_builder([*x_train, *unlabelled], scale, [np.asarray(y) / scale for y in y_train])
        val_pairs = pair_builder(x_val, scale, [np.asarray(y) / scale for y in y_val])
        if not train_pairs or not val_pairs:
            raise ValueError("Contrastive training and validation each require a trajectory with at least two windows")
        return (*loader_builder(train_pairs, val_pairs, *test, *supervised, *validation, batch_size=batch_size), scale)

    @staticmethod
    def preprocess_contrastive_loss(x_train, y_train, x_val, y_val, x_test, y_test,
batch_size=128):
        """Prepare paired views and supervised point fitting batches.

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
        """
        return ContrastiveDataset.contrastive_partitions((x_train, y_train), (x_val, y_val), (x_test, y_test), batch_size,
                                      ContrastiveDataset.create_contrastive_pairs, ContrastiveDataset.create_data_loaders)


trajectory_pairs = ContrastiveDataset.trajectory_pairs
create_contrastive_pairs = ContrastiveDataset.create_contrastive_pairs
make_loader = ContrastiveDataset.make_loader
create_data_loaders = ContrastiveDataset.create_data_loaders
contrastive_partitions = ContrastiveDataset.contrastive_partitions
preprocess_contrastive_loss = ContrastiveDataset.preprocess_contrastive_loss

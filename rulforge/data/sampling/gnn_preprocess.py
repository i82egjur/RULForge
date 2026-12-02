"""Graph-window batches for supervised graph regression."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rulforge.data.partitions import complete_trajectories, training_label_scale


class GraphWindowDataset(Dataset):
    """Dataset for graph window observations.

    Parameters
    ----------
    X_train : array-like
        Window array of shape (windows, time, sensors).
    y_train : sequence of array-like
        Per-run training RUL vectors aligned with the windows, in dataset
        units.
    """
    def __init__(self, X_train, y_train):
        """See the class documentation for initialization parameters."""
        super().__init__()

        X_train = torch.as_tensor(X_train, dtype=torch.float32)
        y_train = torch.as_tensor(y_train, dtype=torch.float32)

        if X_train.dim() not in (2, 3):
            raise ValueError("Graph windows must be shaped (batch, time[, sensors])")
        if X_train.dim() == 2:
            X_train = X_train.unsqueeze(-1)
        X_train = X_train.transpose(1, 2)
        if len(y_train.shape) == 1:
            y_train = y_train.unsqueeze(-1)

        self.x_data = X_train
        self.y_data = y_train

        self.len = X_train.shape[0]

    def __getitem__(self, index):
        """Return the item at the requested index.

        Parameters
        ----------
        index : int
            Zero-based item index.

        Returns
        -------
        tuple of torch.Tensor
            One float32 graph window (sensors, time) and its RUL target.
        """
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return self.len

    @staticmethod
    def preprocessing_fcstgnn(x_train, y_train, x_val, y_val, x_test, y_test,
batch_size=64, complete_only=True):
        """Prepare learning and evaluation splits for graph regression.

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
            Positive number of examples per batch. Default is ``64``.
        """
        features, targets = complete_trajectories(x_train, y_train) if complete_only else (x_train, y_train)
        max_rul = training_label_scale(targets)

        def pack(x, y):
            return {"samples": np.concatenate(x), "labels": np.concatenate(y) / max_rul,
                    "max_ruls": max_rul}

        return pack(features, targets), pack(x_val, y_val), pack(x_test, y_test), max_rul

    @staticmethod
    def graph_loader(samples, targets, batch_size):
        """Batch channel-first sensor graph windows with their RUL labels.

        Parameters
        ----------
        samples : torch.Tensor
            Floating samples with predictive draws on the first axis.
        targets : torch.Tensor
            Reference values aligned with the predictions.
        batch_size : int
            Positive number of examples per batch.
        """
        return DataLoader(GraphWindowDataset(samples, targets), batch_size=batch_size)


preprocessing_fcstgnn = GraphWindowDataset.preprocessing_fcstgnn
graph_loader = GraphWindowDataset.graph_loader

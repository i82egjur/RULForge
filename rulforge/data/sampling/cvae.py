"""Sampling and data loaders for contrastive variational reconstruction."""
import numpy as np
from torch.utils.data import DataLoader

from rulforge.data.partitions import training_label_scale
from rulforge.data.windows import WindowDataset, regression_loaders


class ConditionalSampling:
    @staticmethod
    def create_data_loaders(
        unlabeled_w_train,
        test_windows, test_ruls,
        x_train, y_train,
        x_val, y_val,
        batch_size: int = 64
    ):
        """Package method-specific observations and targets in loaders.

        Parameters
        ----------
        unlabeled_w_train : array-like
            Flattened sensor windows of shape (windows, time, channels).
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
        unlabelled = WindowDataset(unlabeled_w_train, eager=False)
        representation = DataLoader(unlabelled, batch_size=batch_size, shuffle=True)
        train, validation, test = regression_loaders(
            (x_train, y_train), (x_val, y_val), (test_windows, test_ruls), batch_size, eager=False)
        return (train, representation), validation, test

    @staticmethod
    def preprocess_contrastive(
        x_train_in, y_train, x_val_in, y_val, x_test, y_test, batch_size=64, unlabelled=()
    ):
        """Prepare variational reconstruction and labelled regression data.

        Parameters
        ----------
        x_train_in : sequence of array-like
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : sequence of array-like
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        x_val_in : sequence of array-like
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
        n_fails = len(x_train_in)
        idx = [i for i in range(n_fails) if y_train[i][-1] <= 1]
        idx_un = [i for i in range(n_fails) if y_train[i][-1] > 1]

        if not idx:
            raise ValueError("CVAE requires labelled complete training trajectories")

        x_train_regress_label = np.concatenate([x_train_in[index] for index in idx], axis=0)
        labelled = [y_train[index] for index in idx]
        max_rul = training_label_scale(labelled)
        y_train_regress_label = np.concatenate(labelled).flatten() / max_rul
        auxiliary = [*[x_train_in[index] for index in idx_un], *unlabelled]
        if not auxiliary:
            raise ValueError("CVAE requires unlabelled or truncated training trajectories")
        x_train_regress_unlabel = np.concatenate(auxiliary, axis=0)

        x_val = np.concatenate(x_val_in, axis=0)  # shape = (sum_i n_windows_i, 30, 14)
        y_val = np.concatenate(y_val, axis=0)  / max_rul
        x_test = np.concatenate(x_test, axis=0)  # shape = (sum_i n_windows_i, 30, 14)
        y_test = np.concatenate(y_test, axis=0)   / max_rul


        # 6) DataLoaders
        tr, val, test = ConditionalSampling.create_data_loaders(
            x_train_regress_unlabel,
            x_test, y_test,
            x_train_regress_label, y_train_regress_label,
            x_val, y_val,
            batch_size=batch_size
        )

        return tr, val, test, max_rul


create_data_loaders = ConditionalSampling.create_data_loaders
preprocess_contrastive = ConditionalSampling.preprocess_contrastive

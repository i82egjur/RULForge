"""Sampling and data loaders for contrastive variational reconstruction."""
import numpy as np
from torch.utils.data import DataLoader

from rulforge.data.windows import WindowDataset, regression_loaders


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


def preprocess_contrastive(
    x_train_in, y_train, x_val_in, y_val, x_test, y_test, censored_prop=0.99, batch_size=64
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
    censored_prop : float or None
        Fraction of eligible trajectories selected for censoring, normally in
        [0, 1]. Default is ``0.99``.
    batch_size : int
        Positive number of examples per batch. Default is ``64``.
    """
    max_rul = np.max([np.max(y_i) for y_i in y_train])

    n_fails = len(x_train_in)
    idx = [i for i in range(n_fails) if y_train[i][-1] <= 1]
    idx_un = [i for i in range(n_fails) if y_train[i][-1] > 1]

    if not idx or not idx_un:
        raise ValueError("CVAE requires both complete and censored training engines")

    x_train_regress_label = np.concatenate(list(np.asarray(x_train_in, dtype=object)[idx]), axis=0)  
    y_train_regress_label = np.concatenate(list(np.asarray(y_train, dtype=object)[idx]), axis=0).flatten()  / max_rul
    x_train_regress_unlabel = np.concatenate(list(np.asarray(x_train_in, dtype=object)[idx_un]), axis=0)  

    x_val = np.concatenate(x_val_in, axis=0)  # shape = (sum_i n_windows_i, 30, 14)
    y_val = np.concatenate(y_val, axis=0)  / max_rul
    x_test = np.concatenate(x_test, axis=0)  # shape = (sum_i n_windows_i, 30, 14)
    y_test = np.concatenate(y_test, axis=0)   / max_rul


    # 6) DataLoaders
    tr, val, test = create_data_loaders(
        x_train_regress_unlabel,
        x_test, y_test,
        x_train_regress_label, y_train_regress_label,
        x_val, y_val,
        batch_size=batch_size
    )

    return tr, val, test, max_rul

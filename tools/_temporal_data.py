"""Trajectory batches for the temporal diffusion research benchmark."""
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from rulforge.data.windows import minimum_batch_loader, regression_loaders


class SurvivalDataset(Dataset):
    """Dataset for survival observations.

    Parameters
    ----------
    x_list : sequence of array-like
        Ordered trajectory arrays of shape (windows, time, channels).
    y_list : sequence of array-like
        Per-trajectory RUL vectors aligned to the sensor windows.
    max_rul : float or None
        RUL scale or cap in dataset units, according to the component. Default
        is ``None``.
    observed_times : sequence of array-like or None
        Elapsed observation times aligned to the per-trajectory window data.
        Default is ``None``.
    labelled_count : int or None
        Number of leading trajectories with known failure times. None uses
        all trajectories. Later trajectories use observed time coordinates.
    """
    def __init__(self, x_list, y_list, max_rul=None, observed_times=None, *, labelled_count=None):

        """See the class documentation for initialization parameters."""
        targets = [np.asarray(y, dtype=np.float32).reshape(-1) for y in y_list]
        labelled_count = len(targets) if labelled_count is None else labelled_count

        self.max_rul = float(max(max(float(y.max()) for y in targets), 1.0)
                            if max_rul is None else max_rul)

        if observed_times is None:
            observed_times = [np.arange(len(y), dtype=np.float32) for y in targets]
        times = [np.asarray(t, dtype=np.float32).reshape(-1) for t in observed_times]
        if any(len(t) != len(y) or not np.isfinite(t).all() or
               np.any(np.diff(t) < 0) for t, y in zip(times, targets)):
            raise ValueError("Observed times must be finite, aligned, and non-decreasing")


        self.indices, self.x_data, self.y_data = [], [], []
        self.event_map, self.label_map, self.ttf_map, self.time_map = {}, {}, {}, {}
        for f_idx, (x, y, time) in enumerate(
                zip(x_list, targets, times)):
            x = np.asarray(x, dtype=np.float32)
            if len(x) != len(y) or not np.isfinite(x).all():
                raise ValueError("Features and targets must be aligned and finite")
            self.x_data.append(torch.from_numpy(np.ascontiguousarray(x)))
            self.y_data.append(torch.from_numpy(y.copy()) / self.max_rul)
            self.ttf_map[f_idx] = float(y[0]) if f_idx < labelled_count else float("nan")
            self.time_map[f_idx] = time - time[0]
            self.indices.extend((f_idx, i) for i in range(len(y)))


    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.indices)

    def __getitem__(self, idx):
        """Return the item at the requested index.

        Parameters
        ----------
        idx : int
            Zero-based item index.

        Returns
        -------
        tuple
            Float32 window, normalized pair coordinate, normalized initial time
            to failure (NaN for unlabelled runs), normalized elapsed time, and
            trajectory ID.
        """
        f_idx, w_idx = self.indices[idx]
        return (
            self.x_data[f_idx][w_idx], self.y_data[f_idx][w_idx],
            torch.tensor(self.ttf_map[f_idx] / self.max_rul, dtype=torch.float32),
            torch.tensor(self.time_map[f_idx][w_idx] / self.max_rul, dtype=torch.float32),
            f_idx
        )

    @staticmethod
    def create_data_loaders(train_pairs, val_pairs, test_windows, test_ruls,
                            x_train, y_train, x_val, y_val, batch_size=64):
        # The temporal objective uses replacement sampling even for large datasets.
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
        sampler = RandomSampler(train_pairs, replacement=True, num_samples=max(len(train_pairs), 30 * batch_size))
        train_temporal = DataLoader(train_pairs, batch_size=batch_size, sampler=sampler, drop_last=True)
        val_temporal = DataLoader(val_pairs, batch_size=batch_size)
        train, validation, test = regression_loaders(
            (x_train, y_train), (x_val, y_val), (test_windows, test_ruls), batch_size,
            train_loader=partial(minimum_batch_loader, min_batches=60))
        return (train, train_temporal), (validation, val_temporal), test

    @staticmethod
    def derive_cicles_from_beginning(x, step_data):

        """Construct equally spaced observation times from each trajectory start.

        Parameters
        ----------
        x : torch.Tensor
            Floating-point input to this layer.
        step_data : float
            Time increment between consecutive windows.
        """
        return [list(range(0, len(unit) * step_data, step_data)) for unit in x]

    @staticmethod
    def preprocess_temporal_loss(
        x_train_in, y_train, x_val_in, y_val, x_test, y_test, batch_size=512, *, unlabelled=()
        ):


        """Build censored trajectory and labelled loaders for temporal diffusion.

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
            Positive number of examples per batch. Default is ``512``.
        unlabelled : sequence of array-like
            Sensor-only runs with unit-spaced observations. Their observed step
            gaps support temporal pretraining without failure-time targets.
        """
        n_fails = len(x_train_in)
        idx = [i for i in range(n_fails) if y_train[i][-1] <= 1]
        if not idx:
            raise ValueError("Temporal regression requires a labelled complete training trajectory")


        step_data = 1

        temporal_features = [*x_train_in, *unlabelled]
        cicles_from_beginning_train = SurvivalDataset.derive_cicles_from_beginning(temporal_features, step_data)
        cicles_from_beginning_val = SurvivalDataset.derive_cicles_from_beginning(x_val_in, step_data)


        max_observed_cycles = np.max([np.max(c) for c in cicles_from_beginning_train])
        if max_observed_cycles <= 0:
            raise ValueError("Temporal pretraining requires at least one multi-window trajectory")

        # The temporal objective takes earlier minus later coordinates.
        # A decreasing observation index yields elapsed steps without a failure time.
        temporal_targets = [*y_train, *(-np.arange(len(run), dtype=np.float32) for run in unlabelled)]
        train_ds = SurvivalDataset(temporal_features, temporal_targets, max_rul=max_observed_cycles,
                                   observed_times=cicles_from_beginning_train, labelled_count=len(y_train))
        val_ds = SurvivalDataset(x_val_in, y_val, max_rul=max_observed_cycles, observed_times=cicles_from_beginning_val)


        x_train_regress = np.concatenate([x_train_in[i] for i in idx], axis=0)
        x_val = np.concatenate(x_val_in, axis=0)
        x_test = np.concatenate(x_test, axis=0)

        y_train_regress = np.concatenate([y_train[i] for i in idx], axis=0) / max_observed_cycles
        y_val = np.concatenate(y_val, axis=0)  / max_observed_cycles
        y_test = np.concatenate(y_test, axis=0)   / max_observed_cycles

        # 6) DataLoaders
        tr, val, test =  SurvivalDataset.create_data_loaders(
            train_ds, val_ds,
            x_test, y_test,
            x_train_regress, y_train_regress,
            x_val, y_val,
            batch_size=batch_size
        )

        return tr, val, test, max_observed_cycles

    @staticmethod
    def triu_indices(row, col=None, offset=0, device=None):
        """Return upper-triangular long indices in row-major order.

        Parameters
        ----------
        row : int or None
            Row and column counts of the triangle. An omitted column count uses
            row.
        col : int or None
            Row and column counts of the triangle. An omitted column count uses
            row. Default is ``None``.
        offset : int
            Diagonal offset, with the main diagonal at zero. Default is ``0``.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU. Default is ``None``.

        Returns
        -------
        torch.LongTensor
            Row and column indices of shape (2, indices).
        """
        if col is None:
            col = row
        if row < 0 or col < 0:
            raise ValueError("row and col must be non-negative")
        rows, cols = np.triu_indices(row, k=offset, m=col)
        indices = torch.from_numpy(np.stack((rows, cols))).long()
        return indices if device is None else indices.to(device=device)

    @staticmethod
    def build_within_trajectory_pairs(
        delta,
        trajectory_idx,
        min_delta=0.0,
        max_delta=0.1,
    ):
        """Select chronological pairs within each trajectory and the requested gap
        range.

        Parameters
        ----------
        delta : numpy.ndarray
            Gaussian location, usually prediction minus the observed target.
        trajectory_idx : torch.Tensor
            One trajectory identifier per window.
        min_delta : float
            Lower or upper bound on the allowed chronological gap. Default is
            ``0.0``.
        max_delta : float
            Lower or upper bound on the allowed chronological gap. Default is
            ``0.1``.

        Returns
        -------
        tuple of torch.Tensor
            Earlier indices, later indices and positive gaps for the retained
            pairs.
        """
        delta = delta.reshape(-1)
        trajectory_idx = trajectory_idx.reshape(-1).to(delta.device)

        all_i, all_j, all_delta = [], [], []

        for trajectory in torch.unique(trajectory_idx):
            indices = (trajectory_idx == trajectory).nonzero().reshape(-1)

            if indices.numel() < 2:
                continue

            _, order = torch.sort(delta[indices], descending=False)
            indices = indices[order]

            pair_positions = SurvivalDataset.triu_indices(
                indices.numel(),
                indices.numel(),
                offset=1,
                device=delta.device,
            )

            i = indices[pair_positions[0]]
            j = indices[pair_positions[1]]

            pair_diff = delta[j] - delta[i]

            valid = pair_diff > float(min_delta)

            if max_delta is not None:
                valid = valid & (pair_diff <= float(max_delta))

            valid = valid.nonzero().reshape(-1)

            if valid.numel():
                all_i.append(i[valid])
                all_j.append(j[valid])
                all_delta.append(pair_diff[valid])

        if not all_i:
            empty = torch.empty(
                0,
                dtype=torch.long,
                device=delta.device,
            )
            return empty, empty.clone(), delta.new_empty(0)

        return (
            torch.cat(all_i),
            torch.cat(all_j),
            torch.cat(all_delta),
        )


create_data_loaders = SurvivalDataset.create_data_loaders
derive_cicles_from_beginning = SurvivalDataset.derive_cicles_from_beginning
preprocess_temporal_loss = SurvivalDataset.preprocess_temporal_loss
triu_indices = SurvivalDataset.triu_indices
build_within_trajectory_pairs = SurvivalDataset.build_within_trajectory_pairs

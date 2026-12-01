"""Sampling of endpoint pairs from the same degradation trajectory."""
from rulforge.data.windows import WindowDataset

from torch.utils.data import DataLoader
import numpy as np

import torch
from torch.utils.data import Dataset


class SiameseDataset(Dataset):
    """Pairs are sampled STRICTLY within the same unit_id (no mixing across
    engines).

    Assumes windows shape (N, L, C) and labels shape (N,).

    Parameters
    ----------
    windows : array-like
        Input windows in observation order, aligned with labels and unit IDs.
    labels : array-like
        One temporal coordinate per observation, in a consistent time or RUL
        unit.
    unit_ids : torch.Tensor
        One trajectory identifier per window.
    """
    def __init__(self, windows, labels, unit_ids):
        """See the class documentation for initialization parameters."""
        self.windows = windows
        self.labels = labels
        self.unit_ids = np.asarray(unit_ids).astype(int)
        self.n = len(self.labels)

        # precompute indices per unit for fast intra-unit sampling
        self.by_unit = {}
        for idx, u in enumerate(self.unit_ids):
            self.by_unit.setdefault(u, []).append(idx)

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return self.n

    def __getitem__(self, idx):
        # anchor
        """Return the item at the requested index.

        Parameters
        ----------
        idx : int
            Zero-based item index.

        Returns
        -------
        tuple
            Pair of endpoint windows, and target scalars for each endpoint and
            their signed difference.
        """
        x1 = self.windows[idx]    # (L, C)
        y1 = self.labels[idx]
        u  = int(self.unit_ids[idx])

        # choose j within the same unit (avoid idx itself)
        cand = np.asarray(self.by_unit[u])

        if len(cand) > 1:
            j = idx

            if np.sum(cand>idx) > 1:
                j = int(np.random.choice(cand[cand > idx]))
            else:
                j = idx

        else:
            # fallback: if a unit has only one window, pick any other index
            j = idx

        x2 = self.windows[j]
        y2 = self.labels[j]

        # signed difference (direction matters)
        delta_y = y1 - y2

        # to tensors; keep (L, C) and permute later in forward
        x1 = torch.tensor(x1, dtype=torch.float32)
        x2 = torch.tensor(x2, dtype=torch.float32)
        y1 = torch.tensor(y1, dtype=torch.float32)
        y2 = torch.tensor(y2, dtype=torch.float32)
        delta_y = torch.tensor(delta_y, dtype=torch.float32)

        return (x1, x2), (y1, y2, delta_y)

    @staticmethod
    def _concat_with_unit_ids(x_list, y_list):
        """
        x_list: list of arrays, each (N_i, L, C) for one unit
        y_list: list of arrays, each (N_i,) aligned with x_list[i]
        returns: X (sum N_i, L, C), Y (sum N_i,), unit_ids (sum N_i,)
        """
        xs, ys, uids = [], [], []
        uid = 0
        for Xi, Yi in zip(x_list, y_list):
            Xi = np.asarray(Xi)
            Yi = np.asarray(Yi).reshape(-1)
            xs.append(Xi)
            ys.append(Yi)
            uids.append(np.full(len(Yi), uid, dtype=np.int32))
            uid += 1
        X = np.concatenate(xs, axis=0) if len(xs) else np.empty((0, 0, 0))
        Y = np.concatenate(ys, axis=0) if len(ys) else np.empty((0,))
        unit_ids = np.concatenate(uids, axis=0) if len(uids) else np.empty((0,), dtype=np.int32)
        return X, Y, unit_ids

    @staticmethod
    def preprocessing_siamese(
        x_train, y_train, x_val, y_val, x_test, y_test,
        batch_size: int = 128, seed: int = 40
    ):
        """Prepare within-unit pairs and point evaluation windows.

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
            unchanged. Default is ``40``.
        """
        np.random.seed(seed)
        torch.manual_seed(seed)

        n_fails = len(x_train)
        idx = [i for i in range(n_fails) if y_train[i][-1] <= 1]

        x_train = [x_train[i] for i in idx]
        y_train = [y_train[i] for i in idx]

        # concatena por split y crea unit_ids
        x_train_np, y_train_np, unit_train = SiameseDataset._concat_with_unit_ids(x_train, y_train)
        x_val_np,   y_val_np,   unit_val   = SiameseDataset._concat_with_unit_ids(x_val,   y_val)
        x_test_np   = np.concatenate(x_test, axis=0)
        y_test_np   = np.concatenate(y_test, axis=0).flatten()


        # detectar si ya vienen normalizadas (sliding_window con RUL_max)
        y_max = float(np.max(y_train_np)) if len(y_train_np) > 0 else 1.0
        if y_max <= 1.000001:
            label_scale = 1.0  # ya están en [0,1]; no tocar
        else:
            # normaliza por el máx de train para mantener compatibilidad
            label_scale = y_max
            y_train_np = y_train_np / label_scale
            y_val_np   = y_val_np   / label_scale
            y_test_np  = y_test_np  / label_scale

        # Datasets
        train_ds = SiameseDataset(windows=x_train_np, labels=y_train_np, unit_ids=unit_train)
        valid_ds = SiameseDataset(windows=x_val_np,   labels=y_val_np,   unit_ids=unit_val)
        test_ds  = WindowDataset(x_test_np, y_test_np)  # inferencia normal


        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  drop_last=False)
        valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, drop_last=False)
        test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, drop_last=False)

        # label_scale mantiene el nombre "max_rul" de tu return para no romper código
        return train_loader, valid_loader, test_loader, label_scale


# -------- util interno: concatena y crea unit_ids sin cambiar la signature --------


preprocessing_siamese = SiameseDataset.preprocessing_siamese

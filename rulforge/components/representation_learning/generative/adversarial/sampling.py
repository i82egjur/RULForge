"""Labelled failure windows and censored histories for adversarial training."""

import numpy as np
import torch
from rulforge.data.windows import WindowDataset
from torch.utils.data import Dataset, DataLoader
from sklearn.neighbors import NearestNeighbors
from .min_iterations_sampler import MinIterationsSampler


"""DataLoaders para SRGAN-S inspirados en He et al. (2022).

Entradas: listas por unidad de ventanas X_i (N_i, T, F) y RUL y_i (N_i,).
Se conservan dos loaders de entrenamiento: supervisado y censurado.
El vecino se busca SOLO entre unidades de fallo del conjunto de entrenamiento.
IMPORTANTE: t se reconstruye suponiendo ventanas deslizantes de stride=1,
comenzando en el primer ciclo observado. Para otros intervalos, pasar times_*.
"""


class CensoredRULDataset(Dataset):
    """Represent one entire censored trajectory per item.

    Parameters
    ----------
    x_units : sequence of array-like
        Chronological per-unit windows of shape (windows, time, channels).
    censored_ids : sequence of int
        Indices of the censored trajectories in their respective split.
    reference_x : array-like
        Complete reference windows of shape (windows, time, channels).
    reference_y : array-like
        RUL vector aligned with the complete reference windows.
    k_neighbors : int
        Positive number of neighboring reference observations to consider.
        Default is ``5``.
    times_by_unit : sequence of array-like or None
        Per-unit observation times aligned to chronological windows, in target
        units. Default is ``None``.
    """
    def __init__(self, x_units, censored_ids, reference_x, reference_y,
                 k_neighbors=5, times_by_unit=None):
        """See the class documentation for initialization parameters."""
        if len(reference_x) == 0:
            raise ValueError('No hay ventanas completas para ajustar k-NN')
        self.x_units = x_units
        self.censored_ids = list(censored_ids)
        self.reference_x = torch.as_tensor(reference_x, dtype=torch.float32)
        self.reference_y = torch.as_tensor(reference_y, dtype=torch.float32)
        if k_neighbors < 1:
            raise ValueError('k_neighbors debe ser positivo')
        self.time_arrays = []
        self.candidate_indices = []

        nn = NearestNeighbors(n_neighbors=min(k_neighbors, len(reference_x)))
        nn.fit(reference_x.reshape(len(reference_x), -1))
        for unit_id in self.censored_ids:
            w = x_units[unit_id]
            times = None if times_by_unit is None else times_by_unit[unit_id]
            self.time_arrays.append(torch.from_numpy(CensoredRULDataset._time_axis(w, times)))
            indices = nn.kneighbors(w.reshape(len(w), -1), return_distance=False)
            self.candidate_indices.append(indices.astype(np.int64))

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.censored_ids)

    def __getitem__(self, idx):
        """Return the item at the requested index.

        Parameters
        ----------
        idx : int
            Zero-based item index.

        Returns
        -------
        dict
            Float32 prefix x_c and neighbor windows x_neighbor (windows, time,
            channels), normalized neighbor RULs, observation times t, censor
            endpoint t_c and trajectory ID.
        """
        unit_id = self.censored_ids[idx]
        x_c = torch.as_tensor(self.x_units[unit_id], dtype=torch.float32)
        t = self.time_arrays[idx]
        candidates = self.candidate_indices[idx]
        # Un candidato entre los k para cada ventana, distinto por acceso.
        draw = np.random.randint(candidates.shape[1], size=len(candidates))
        neighbor_indices = candidates[np.arange(len(candidates)), draw]
        return {
            'x_c': x_c,
            't': t,
            't_c': t[-1].clone(),
            'x_neighbor': self.reference_x[neighbor_indices],
            'y_neighbor': self.reference_y[neighbor_indices],
            'trajectory_id': torch.tensor(unit_id, dtype=torch.long),
        }

    @staticmethod
    def _as_units(x, y):
        x_units = [np.asarray(u, dtype=np.float32) for u in x]
        y_units = [np.asarray(v, dtype=np.float32).reshape(-1) for v in y]
        if len(x_units) != len(y_units):
            raise ValueError('Número de unidades X e y distinto')
        for i, (a, b) in enumerate(zip(x_units, y_units)):
            if a.ndim != 3 or len(a) != len(b):
                raise ValueError('La unidad %d debe tener X=(N,T,F) e y=(N,)' % i)
        return x_units, y_units

    @staticmethod
    def _partition(x_units, y_units, failure_threshold=1.0):
        """Sigue el criterio de tu código: unidad completa si y[-1] <= 1.
        Ajustar el criterio si los datos están previamente normalizados o capados.
        """
        complete, censored = [], []
        for i, (_, y) in enumerate(zip(x_units, y_units)):
            if not len(y):
                continue
            (complete if y[-1] <= failure_threshold else censored).append(i)
        return complete, censored

    @staticmethod
    def _time_axis(windows, time_vector=None):
        n, window_size, _ = windows.shape
        if time_vector is not None:
            ts = np.asarray(time_vector, dtype=np.float32).reshape(-1)
            if len(ts) != n:
                raise ValueError('times_* debe aportar un instante por ventana')
            return ts
        # Primera ventana acaba en el ciclo window_size, si el primer ciclo es 1.
        return np.arange(window_size, window_size + n, dtype=np.float32)

    @staticmethod
    def _one_trajectory(batch):
        # Permite diferentes longitudes sin padding; batch_size tiene que ser 1.
        return batch[0]

    @staticmethod
    def create_data_loaders(x_train_complete, y_train_complete,
                            train_x_units, train_censored_ids,
                            x_val_complete, y_val_complete,
                            val_x_units, val_censored_ids,
                            x_test, y_test,
                            batch_size=64, k_neighbors=10,
                            times_train=None, times_val=None):

        # def make_train_loader(ds, bs, collate_fn=None):
        #     n_batches = math.ceil(len(ds) / bs)

        #     kwargs = {
        #         "dataset": ds,
        #         "batch_size": bs
        #     }

        #     # Solo pasar collate_fn cuando exista
        #     if collate_fn is not None:
        #         kwargs["collate_fn"] = collate_fn

        #     if n_batches < 30:
        #         kwargs["sampler"] = RandomSampler(
        #             ds,
        #             replacement=True,
        #             num_samples=30 * bs
        #         )
        #     else:
        #         kwargs["shuffle"] = True

        #     return DataLoader(**kwargs)

        """Package method-specific observations and targets in loaders.

        Parameters
        ----------
        x_train_complete : array-like
            Flattened sensor windows of shape (windows, time, channels).
        y_train_complete : array-like
            RUL labels for the complete-trajectory windows.
        train_x_units : sequence of array-like
            Chronological per-unit windows of shape (windows, time, channels).
        train_censored_ids : sequence of int
            Indices of the censored trajectories in their respective split.
        x_val_complete : array-like
            Flattened sensor windows of shape (windows, time, channels).
        y_val_complete : array-like
            RUL labels for the complete-trajectory windows.
        val_x_units : sequence of array-like
            Chronological per-unit windows of shape (windows, time, channels).
        val_censored_ids : sequence of int
            Indices of the censored trajectories in their respective split.
        x_test : sequence of array-like
            Test runs in evaluation order, each containing windows of shape (time,
            channels).
        y_test : sequence of array-like
            Test RUL targets in dataset units, aligned to windows or terminal
            windows as required by the sampler.
        batch_size : int
            Positive number of examples per batch. Default is ``64``.
        k_neighbors : int
            Positive number of neighboring reference observations to consider.
            Default is ``10``.
        times_train : sequence of array-like or None
            Per-unit observation times aligned to chronological windows, in target
            units. Default is ``None``.
        times_val : sequence of array-like or None
            Per-unit observation times aligned to chronological windows, in target
            units. Default is ``None``.
        """
        def make_train_loader(ds, bs, collate_fn=None):
            sampler = MinIterationsSampler(ds, bs, min_batches=30)

            kwargs = {
                "dataset": ds,
                "batch_size": bs,
                "sampler": sampler
            }

            if collate_fn is not None:
                kwargs["collate_fn"] = collate_fn

            return DataLoader(**kwargs)

        supervised_train = make_train_loader(
            WindowDataset(x_train_complete, np.asarray(y_train_complete).reshape(-1)),
            batch_size
        )

        supervised_val = DataLoader(
            WindowDataset(x_val_complete, np.asarray(y_val_complete).reshape(-1)),
            batch_size=batch_size, shuffle=False
        )

        test = DataLoader(
            WindowDataset(x_test, np.asarray(y_test).reshape(-1)),
            batch_size=batch_size, shuffle=False
        )

        def censored_loader(x_units, ids, times, shuffle):
            if not ids:
                return None

            ds = CensoredRULDataset(
                x_units, ids, x_train_complete, y_train_complete,
                k_neighbors=k_neighbors, times_by_unit=times
            )

            if shuffle:
                return make_train_loader(
                    ds, bs=1, collate_fn=CensoredRULDataset._one_trajectory
                )

            return DataLoader(
                ds, batch_size=1, shuffle=False,
                collate_fn=CensoredRULDataset._one_trajectory
            )

        train_censored = censored_loader(
            train_x_units, train_censored_ids, times_train, True
        )

        val_censored = censored_loader(
            val_x_units, val_censored_ids, times_val, False
        )

        return (supervised_train, train_censored), \
               (supervised_val, val_censored), test

    @staticmethod
    def preprocess_gan(x_train_in, y_train, x_val_in, y_val,
                               x_test, y_test,
                               batch_size=64, k_neighbors=5,
                               times_train=None, times_val=None, validation_labels_known=False,
                               censored_masks=None, unlabelled=()):
        """Prepare failure and suspension histories for adversarial fitting.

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
        k_neighbors : int
            Positive number of neighboring reference observations to consider.
            Default is ``5``.
        times_train : sequence of array-like or None
            Per-unit observation times aligned to chronological windows, in target
            units. Default is ``None``.
        times_val : sequence of array-like or None
            Per-unit observation times aligned to chronological windows, in target
            units. Default is ``None``.
        validation_labels_known : bool
            Use ground-truth validation RUL where the method can exploit it.
            Default is ``False``.
        """
        train_x, train_y = CensoredRULDataset._as_units(x_train_in, y_train)
        val_x, val_y = CensoredRULDataset._as_units(x_val_in, y_val)
        test_x, test_y = CensoredRULDataset._as_units(x_test, y_test)
        max_rul = float(max(np.max(y) for y in train_y if len(y)))
        if max_rul <= 0:
            raise ValueError('max_rul debe ser positivo')

        # El umbral de 1 está en unidades originales, antes de normalizar.
        if censored_masks is None:
            train_complete, train_censored = CensoredRULDataset._partition(train_x, train_y)
        else:
            if any(np.any(mask) != np.all(mask) for mask in censored_masks):
                raise ValueError("Adversarial censoring requires whole-trajectory masks")
            train_complete = [index for index, mask in enumerate(censored_masks) if not np.any(mask)]
            train_censored = [index for index, mask in enumerate(censored_masks) if np.any(mask)]
        if len(unlabelled):
            if times_train is not None:
                times_train = [*times_train, *[None for _ in unlabelled]]
            train_censored.extend(range(len(train_x), len(train_x) + len(unlabelled)))
            train_x.extend(unlabelled)
        if validation_labels_known:
            val_complete, val_censored = list(range(len(val_x))), []
        else:
            val_complete, val_censored = CensoredRULDataset._partition(val_x, val_y)
        if not train_complete:
            raise ValueError('No se han encontrado trayectorias completas en entrenamiento')
        if not val_complete:
            raise ValueError('No se han encontrado trayectorias completas en validación')

        x_tr = np.concatenate([train_x[i] for i in train_complete])
        y_tr = np.concatenate([train_y[i] for i in train_complete]) / max_rul
        x_va = np.concatenate([val_x[i] for i in val_complete])
        y_va = np.concatenate([val_y[i] for i in val_complete]) / max_rul
        x_te = np.concatenate(test_x, axis=0)
        y_te = np.concatenate(test_y, axis=0) / max_rul

        tr, val, test = CensoredRULDataset.create_data_loaders(
            x_tr, y_tr, train_x, train_censored,
            x_va, y_va, val_x, val_censored,
            x_te, y_te, batch_size=batch_size, k_neighbors=k_neighbors,
            times_train=times_train, times_val=times_val)
        return tr, val, test, max_rul


create_data_loaders = CensoredRULDataset.create_data_loaders
preprocess_gan = CensoredRULDataset.preprocess_gan

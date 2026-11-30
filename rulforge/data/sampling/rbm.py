"""Within-trajectory window pairs for convolutional pretraining."""
import numpy as np
from typing import List, Optional, Tuple, Union
import torch
from torch.utils.data import Dataset, DataLoader

# -------------------------------
# Utilidades
# -------------------------------


# -------------------------------
# Dataset por pares (Iterable)
# -------------------------------

class PairedCMAPSS(Dataset):
    """Sample within-trajectory window pairs for temporal supervision.

    Parameters
    ----------
    features : List[Union[np.ndarray, torch.Tensor]]
        Chronological windows grouped by trajectory. Each window is (time,
        channels).
    labels : List[Union[np.ndarray, torch.Tensor]] or None
        One temporal coordinate per observation, in a consistent time or RUL
        unit.
    max_rul : float
        RUL scale or cap in dataset units, according to the component.
    mode : str
        Target convention for the paired-window relative time. Default is
        ``'linear'``.
    min_distance : int
        Minimum separation between paired windows within a trajectory. Default
        is ``1``.
    samples_per_epoch : int or None
        Number of pairs to draw per epoch, or the dataset's default length.
        Default is ``None``.
    deterministic : bool
        Make pair selection reproducible from the supplied seed and item index.
        Default is ``False``.
    seed : int
        Random seed. Pass None where supported to leave global random state
        unchanged. Default is ``42``.
    """
    def __init__(
        self,
        features: List[Union[np.ndarray, torch.Tensor]],
        labels: Optional[List[Union[np.ndarray, torch.Tensor]]],
        max_rul: float,
        mode: str = "linear",
        min_distance: int = 1,
        samples_per_epoch: Optional[int] = None,
        deterministic: bool = False,
        seed: int = 42,
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()
        assert mode in {"linear", "piecewise", "labeled"}
        self.mode = mode
        self.min_distance = int(min_distance)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.max_rul = float(max_rul if max_rul > 0 else 1.0)

        # Normaliza/valida runs
        self._runs: List[torch.Tensor] = [PairedCMAPSS._to_tensor_run(r) for r in features]
        self._labels: Optional[List[torch.Tensor]] = None
        if labels is not None and mode == "labeled":
            self._labels = [torch.as_tensor(y, dtype=torch.float32) for y in labels]
            # Comprobación de longitudes
            for r, y in zip(self._runs, self._labels):
                if len(y) != r.shape[0]:
                    raise ValueError(f"Longitud de y ({len(y)}) != T de la trayectoria ({r.shape[0]}).")

        self._domain_idx = np.arange(len(self._runs), dtype=np.int64)

        # Si no especificas samples_per_epoch, aproxima 1 par por "anchor posible"
        if samples_per_epoch is None:
            self.samples_per_epoch = int(sum(max(0, r.shape[0] - self.min_distance) for r in self._runs))
            self.samples_per_epoch = max(self.samples_per_epoch, len(self._runs))  # mínimo: #runs
        else:
            self.samples_per_epoch = int(samples_per_epoch)

        # función de obtención de índices
        if self.mode == "linear":
            self._get_pair_idx = self._get_pair_idx_linear
        elif self.mode == "piecewise":
            self._get_pair_idx = self._get_pair_idx_piecewise
        else:
            self._get_pair_idx = self._get_pair_idx_labeled

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return self.samples_per_epoch

    def __getitem__(self, idx):
        # Reinitialize on the first sample of each pass, matching the original
        # single-worker iterator. DataLoader seeds each worker separately.
        """Return the item at the requested index.

        Parameters
        ----------
        idx : int
            Zero-based item index.

        Returns
        -------
        tuple of torch.Tensor
            Anchor and query windows (time, channels), their clipped normalized
            distance, and an int64 domain label.
        """
        if self.deterministic:
            rng = np.random.default_rng(self.seed + idx)
        else:
            if idx == 0 or not hasattr(self, "_rng"):
                self._rng = np.random.default_rng(self.seed + torch.initial_seed() % (2**32))
            rng = self._rng
        run, anchor, query, distance, domain = self._get_pair_idx(rng)
        return self._build_pair(run, anchor, query, distance, domain)

    # ---------- Estrategias de muestreo ----------

    def _choose_run(self, rng: np.random.Generator) -> Tuple[int, torch.Tensor]:
        ridx = int(rng.integers(0, len(self._runs)))
        return ridx, self._runs[ridx]

    def _get_pair_idx_linear(self, rng: np.random.Generator):
        ridx, run = self._choose_run(rng)
        T = run.shape[0]
        if T <= self.min_distance:
            # trayectoria muy corta: fuerza anchor=0, query=T-1
            anchor_idx, query_idx = 0, T - 1
        else:
            anchor_idx = int(rng.integers(0, T - self.min_distance))
            end_idx = min(T, anchor_idx + int(self.max_rul))  # ventana razonable hasta max_rul
            end_idx = max(end_idx, anchor_idx + self.min_distance + 1)
            query_idx = int(rng.integers(anchor_idx + self.min_distance, end_idx))
        distance = query_idx - anchor_idx  # delta tiempo
        return run, anchor_idx, query_idx, float(distance), int(self._domain_idx[ridx])

    def _get_pair_idx_piecewise(self, rng: np.random.Generator):
        ridx, run = self._choose_run(rng)
        T = run.shape[0]
        mid = T // 2
        if T <= self.min_distance:
            anchor_idx, query_idx = 0, T - 1
        else:
            anchor_idx = int(rng.integers(0, T - self.min_distance))
            # hasta mitad si estamos en la primera mitad; si no, hasta el final
            end_idx = mid if anchor_idx < (mid - self.min_distance) else T
            end_idx = max(end_idx, anchor_idx + self.min_distance + 1)
            query_idx = int(rng.integers(anchor_idx + self.min_distance, end_idx))
        distance = 0.0 if anchor_idx <= mid else float(query_idx - anchor_idx)
        return run, anchor_idx, query_idx, distance, int(self._domain_idx[ridx])

    def _get_pair_idx_labeled(self, rng: np.random.Generator):
        ridx, run = self._choose_run(rng)
        T = run.shape[0]
        y = self._labels[ridx]
        if T <= self.min_distance:
            anchor_idx, query_idx = 0, T - 1
        else:
            anchor_idx = int(rng.integers(0, T - self.min_distance))
            query_idx = int(rng.integers(anchor_idx + self.min_distance, T))
        # Diferencia en etiquetas RUL: y(anchor) - y(query) = -(delta tiempo) si RUL decrece
        distance = float((y[anchor_idx] - y[query_idx]).item())
        return run, anchor_idx, query_idx, distance, int(self._domain_idx[ridx])

    # ---------- Construcción de ejemplo ----------

    def _build_pair(
        self,
        run: torch.Tensor,
        anchor_idx: int,
        query_idx: int,
        distance: float,
        domain_label: int,
    ):
        anchors = run[anchor_idx]                 # (L, C)
        queries = run[query_idx]                  # (L, C)
        delta = torch.tensor(distance, dtype=torch.float32)
        # Normaliza por max_rul global y satura a 1
        distances = torch.clamp(delta / self.max_rul, max=1.0)
        domain = torch.tensor(domain_label, dtype=torch.int64)
        return anchors, queries, distances, domain

    @staticmethod
    def _to_tensor_run(x) -> torch.Tensor:
        """
        Asegura torch.Tensor con dtype float32 y shape (T, L, C).
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        x = x.float()
        if x.dim() != 3:
            raise ValueError(f"Cada trayectoria debe ser (T, L, C), recibido {tuple(x.shape)}.")
        return x

    @staticmethod
    def infer_global_max_rul(y_list: List[Union[np.ndarray, torch.Tensor]]) -> float:
        """Find the global maximum RUL across the supplied trajectories.

        Parameters
        ----------
        y_list : List[Union[np.ndarray, torch.Tensor]]
            Per-trajectory RUL vectors aligned to the sensor windows.
        """
        maxs = []
        for y in y_list:
            if isinstance(y, np.ndarray):
                maxs.append(float(np.max(y)))
            else:
                maxs.append(float(torch.as_tensor(y).max().item()))
        return float(max(maxs)) if maxs else 1.0

    @staticmethod
    def get_paired_train_loader(
        x_train: List[Union[np.ndarray, torch.Tensor]],
        y_train: Optional[List[Union[np.ndarray, torch.Tensor]]],
        batch_size: int,
        max_rul: Optional[float] = None,
        mode: str = "linear",
        min_distance: int = 1,
        samples_per_epoch: Optional[int] = None,
        deterministic: bool = False,
        seed: int = 42,
        num_workers: int = 0,
        pin_memory: bool = True,
    ) -> DataLoader:

        """Get paired train loader.

        Parameters
        ----------
        x_train : List[Union[np.ndarray, torch.Tensor]]
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : List[Union[np.ndarray, torch.Tensor]] or None
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        batch_size : int
            Positive number of examples per batch.
        max_rul : float or None
            RUL scale or cap in dataset units, according to the component. Default
            is ``None``.
        mode : str
            Target convention for the paired-window relative time. Default is
            ``'linear'``.
        min_distance : int
            Minimum separation between paired windows within a trajectory. Default
            is ``1``.
        samples_per_epoch : int or None
            Number of pairs to draw per epoch, or the dataset's default length.
            Default is ``None``.
        deterministic : bool
            Make pair selection reproducible from the supplied seed and item index.
            Default is ``False``.
        seed : int
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``42``.
        num_workers : int
            Nonnegative number of data-loading worker processes. Default is ``0``.
        pin_memory : bool
            Use pinned host memory for loader batches. Default is ``True``.
        """
        if max_rul is None:
            max_rul = PairedCMAPSS.infer_global_max_rul(y_train) if y_train is not None else 200.0

        ds = PairedCMAPSS(
            features=x_train,
            labels=y_train if mode == "labeled" else None,
            max_rul=max_rul,
            mode=mode,
            min_distance=min_distance,
            samples_per_epoch=samples_per_epoch,
            deterministic=deterministic,
            seed=seed,
        )

        return DataLoader(
            ds,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False

        )

    @staticmethod
    def preprocessing_rbm(
        x_train: List[Union[np.ndarray, torch.Tensor]],
        y_train: List[Union[np.ndarray, torch.Tensor]],
        x_val:   List[Union[np.ndarray, torch.Tensor]],
        y_val:   List[Union[np.ndarray, torch.Tensor]],
        x_test:  List[Union[np.ndarray, torch.Tensor]],
        y_test:  List[Union[np.ndarray, torch.Tensor]],
        batch_size: int = 64,
        mode: str = "linear",            # 'linear' | 'piecewise' | 'labeled'
        min_distance: int = 1,
        samples_per_epoch: Optional[int] = None,
        deterministic: bool = False,
        seed: int = 42,
        num_workers: int = 0,
        pin_memory: bool = True, unlabelled=()
    ):
        """Build paired pretraining and supervised regression loaders.

        Parameters
        ----------
        x_train : List[Union[np.ndarray, torch.Tensor]]
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : List[Union[np.ndarray, torch.Tensor]]
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        x_val : List[Union[np.ndarray, torch.Tensor]]
            Chronological validation runs, one array of shape (windows, time,
            channels) per unit.
        y_val : List[Union[np.ndarray, torch.Tensor]]
            Per-run validation RUL vectors aligned with the windows, in dataset
            units.
        x_test : List[Union[np.ndarray, torch.Tensor]]
            Test runs in evaluation order, each containing windows of shape (time,
            channels).
        y_test : List[Union[np.ndarray, torch.Tensor]]
            Test RUL targets in dataset units, aligned to windows or terminal
            windows as required by the sampler.
        batch_size : int
            Positive number of examples per batch. Default is ``64``.
        mode : str
            Target convention for the paired-window relative time. Default is
            ``'linear'``.
        min_distance : int
            Minimum separation between paired windows within a trajectory. Default
            is ``1``.
        samples_per_epoch : int or None
            Number of pairs to draw per epoch, or the dataset's default length.
            Default is ``None``.
        deterministic : bool
            Make pair selection reproducible from the supplied seed and item index.
            Default is ``False``.
        seed : int
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``42``.
        num_workers : int
            Nonnegative number of data-loading worker processes. Default is ``0``.
        pin_memory : bool
            Use pinned host memory for loader batches. Default is ``True``.
        """


        max_rul = PairedCMAPSS.infer_global_max_rul(y_train)

        y_val = [y/max_rul for y in y_val]
        y_test = [y/max_rul for y in y_test]


        if mode == "labeled" and len(unlabelled):
            raise ValueError("Pair mode labeled requires RUL on every trajectory")
        train_loader_pairs = PairedCMAPSS.get_paired_train_loader(
            x_train=[*x_train, *unlabelled],
            y_train=y_train,
            batch_size=batch_size,
            max_rul=max_rul,
            mode=mode,
            min_distance=min_distance,
            samples_per_epoch=samples_per_epoch,
            deterministic=deterministic,
            seed=seed,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        ## Dataloaders supervisados para evaluación rápida del encoder
        n_fails = len(x_train)
        idx = [i for i in range(n_fails) if y_train[i][-1] <= 1]

        x_train_regress = [x_train[index] for index in idx]

        y_train = [y/max_rul for y in y_train]
        y_train_regress = [y_train[index] for index in idx]


        from rulforge.data.windows import WindowDataset

        def supervised(features, targets, shuffle=False):
            dataset = WindowDataset(np.concatenate(features), np.concatenate(targets), eager=False)
            return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

        train = supervised(x_train_regress, y_train_regress, shuffle=True)
        val = supervised(x_val, y_val)
        test = supervised(x_test, y_test)
        return (train_loader_pairs, train), val, test, max_rul


# -------------------------------
# Dataloaders
# -------------------------------


# -------------------------------
# Función de preprocesado "RBM"
# -------------------------------


infer_global_max_rul = PairedCMAPSS.infer_global_max_rul
get_paired_train_loader = PairedCMAPSS.get_paired_train_loader
preprocessing_rbm = PairedCMAPSS.preprocessing_rbm

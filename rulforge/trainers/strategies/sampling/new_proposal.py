"""Trajectory-aware sampling for ranking and conditional transport."""
import numpy as np
import random
from typing import List
import torch
from torch.utils.data import Dataset, DataLoader

# ------------------------
# Utils
# ------------------------
class CyclesDataset(Dataset):
    """Index sensor windows by their age and failure trajectory.

    Parameters
    ----------
    x_list : sequence of array-like
        Ordered trajectory arrays of shape (windows, time, channels).
    normalize : bool
        Enable normalization for this component. Default is ``True``.
    mtbf : float or None
        Reference lifetime used to normalize trajectory ages where enabled.
        Default is ``None``.
    uncensored : torch.Tensor or None
        Reference trajectory identifier; the first element is used. Default is
        ``None``.
    """
    def __init__(self, x_list, normalize=True, mtbf=None, uncensored=None):


        """See the class documentation for initialization parameters."""
        y_list = [np.arange(len(x)) for x in x_list]

        self.x = np.concatenate(x_list, axis=0)
        self.y = np.concatenate(y_list, axis=0)


        self.uncensored=uncensored
        if normalize:
            if mtbf is None:
                mtbf = np.max([len(xi) for xi in x_list])
            self.y = self.y / mtbf

        fail_ids = []
        for i, xi in enumerate(x_list):
            fail_ids.extend([i] * len(xi))
        self.fail_ids = np.asarray(fail_ids, dtype=int)

        self.x = torch.tensor(self.x, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)
        self.fail_ids = torch.tensor(self.fail_ids, dtype=torch.float32)


    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return len(self.y)

    def __getitem__(self, i):
        """Return the item at the requested index.

        Parameters
        ----------
        i : int
            Zero-based item index.

        Returns
        -------
        tuple
            Sensor window, age coordinate and failure trajectory ID.
        """
        return self.x[i], self.y[i], self.fail_ids[i], i, self.uncensored


def collate_with_mask(batch):
    """Collate with mask.

    Parameters
    ----------
    batch : sequence of tuple
        Samples containing a window, age and failure trajectory ID.
    """
    xs, ys, fids, idxs, uncensored = zip(*batch)
    xs = torch.stack(xs)
    ys = torch.tensor(ys, dtype=torch.float32)
    fids = torch.tensor(fids, dtype=torch.float32)
    idxs = torch.tensor(idxs, dtype=torch.float32)
    uncensored = torch.as_tensor(uncensored[0], dtype=torch.long)

    return xs, ys, fids, idxs, uncensored

def get_fids(x):
    """Get fids.

    Parameters
    ----------
    x : torch.Tensor
        Floating-point input to this layer.
    """
    fail_ids = []
    for i, xi in enumerate(x):
        fail_ids.extend([i] * len(xi))
    
    fail_ids = np.asarray(fail_ids, dtype=int)


    return fail_ids

def build_regression_dataset(x_train: List[List[np.ndarray]],
                                y_train: List, 
                                x_val:   List[List[np.ndarray]],
                                y_val: List, 
                                x_test:  List[List[np.ndarray]],
                                y_test: List, batch_size=256):

    """Build regression dataset.

    Parameters
    ----------
    x_train : List[List[np.ndarray]]
        Chronological training runs, one array of shape (windows, time,
        channels) per unit.
    y_train : List
        Per-run training RUL vectors aligned with the windows, in dataset
        units.
    x_val : List[List[np.ndarray]]
        Chronological validation runs, one array of shape (windows, time,
        channels) per unit.
    y_val : List
        Per-run validation RUL vectors aligned with the windows, in dataset
        units.
    x_test : List[List[np.ndarray]]
        Test runs in evaluation order, each containing windows of shape (time,
        channels).
    y_test : List
        Test RUL targets in dataset units, aligned to windows or terminal
        windows as required by the sampler.
    batch_size : int
        Positive number of examples per batch. Default is ``256``.
    """
    max_rul = np.max([np.max(y_i) for y_i in y_train])


    X_train_arr = np.concatenate(x_train, axis=0)  # shape = (sum_i n_windows_i, 30, 14)


    y_train_arr = np.concatenate(y_train, axis=0)  / max_rul
    X_valid_arr = np.concatenate(x_val, axis=0)  # shape = (sum_i n_windows_i, 30, 14)
    y_valid_arr = np.concatenate(y_val, axis=0)  /max_rul

    X_test_arr = np.concatenate(x_test, axis=0)  # shape = (sum_i n_windows_i, 30, 14)
    y_test_arr = np.concatenate(y_test, axis=0)  / max_rul


    class CmapssDataSet(Dataset):
        def __init__(self, x, y, cicles=None, fail_ids=None):
            self.x = torch.tensor(x, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)

            self.cicles = cicles
            if self.cicles is not None:
                self.cicles = torch.tensor(cicles, dtype=torch.float32)
            
            if fail_ids is not None:
                self.fail_ids = torch.tensor(fail_ids, dtype=torch.float32)

        def __len__(self): return len(self.y)

        def __getitem__(self, i): 
            if (self.cicles is not None) and (self.fail_ids is not None):
                return self.x[i], self.y[i], self.cicles[i], self.fail_ids[i]

            return self.x[i], self.y[i]#, self.fail_ids[i]

    y_cicles_train = np.concatenate([np.asarray(range(len(y))) for y in y_train])

    train_ds = CmapssDataSet(X_train_arr, y_train_arr, y_cicles_train, get_fids(x_train))
    y_cicles_val = np.concatenate([np.asarray(range(len(y))) for y in y_val])

    valid_ds = CmapssDataSet(X_valid_arr, y_valid_arr, y_cicles_val, get_fids(x_val))
    test_ds  = CmapssDataSet(X_test_arr,  y_test_arr)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=len(test_ds), shuffle=False)

    return train_loader, valid_loader, test_loader, max_rul


from torch.utils.data import Sampler
from collections import defaultdict


class BalancedFailSampler(Sampler):
    """Sampler for balanced fail batches.

    Parameters
    ----------
    dataset : str or None
        instancia de CyclesDataset.
    samples_per_fail : int
        nº de muestras por fallo dentro del batch. Default is ``8``.
    n_fails_per_batch : int
        nº de fallos distintos en cada batch. Default is ``4``.
    seed : int or None
        Random seed. Pass None where supported to leave global random state
        unchanged. Default is ``42``.
    mtbf : float or None
        Reference lifetime used to normalize trajectory ages where enabled.
        Default is ``None``.
    N : int
        Number of candidate batches sampled by the balancing procedure. Default
        is ``5``.
    """
    def __init__(self, dataset, samples_per_fail=8, n_fails_per_batch=4, seed=42, mtbf=None, N=5):
        """Initialize BalancedFailSampler.

        Sampler que garantiza un número mínimo de muestras por fallo en cada batch.

        Parameters
        ----------
        dataset : str or None
            instancia de CyclesDataset.
        samples_per_fail : int
            nº de muestras por fallo dentro del batch. Default is ``8``.
        n_fails_per_batch : int
            nº de fallos distintos en cada batch. Default is ``4``.
        seed : int or None
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``42``.
        mtbf : float or None
            Reference lifetime used to normalize trajectory ages where enabled.
            Default is ``None``.
        N : int
            Number of candidate batches sampled by the balancing procedure. Default
            is ``5``.
        """
        self.dataset = dataset 
        self.samples_per_fail = samples_per_fail
        self.n_fails_per_batch = n_fails_per_batch
        self.N = N
        self.rng = random.Random(seed)


        y = self.dataset.y.detach().cpu().numpy()  # [0,1]
        fids = self.dataset.fail_ids.detach().cpu().numpy()
        edges = np.linspace(0.0, 1.0, self.N+1)
        bins_idx = np.digitize(y, edges[1:-1], right=False)  # 0..N-1

        self.fail_to_bin = defaultdict(list)
        for i, (f, b) in enumerate(zip(fids, bins_idx)):
            self.fail_to_bin[(int(f), int(b))].append(i)

        self.fail_ids = np.unique(fids).tolist()
        self.edges = edges
        self.batch_size = self.n_fails_per_batch * self.samples_per_fail
        self.base_k = self.samples_per_fail // self.N
        self.rem = self.samples_per_fail % self.N

    def __iter__2(self):
        for _ in range(self.n_fails_per_batch*self.samples_per_fail):
            fails = self.rng.sample(self.fail_ids, self.n_fails_per_batch)
            batch = []
            for f in fails:
                indices = np.asarray(self.fail_to_indices[f])
                cycles = np.arange(len(indices))

                for i in range(self.N):
                    mask = (cycles >= self.partitions[i] )& (cycles < self.partitions[i+1] )
                    if mask.sum()  >= self.samples_per_fail:
                        print(i, mask.sum())

                        if len(indices[mask]) >= self.samples_per_fail:
                            chosen = self.rng.sample(list(indices[mask]), self.samples_per_fail_per_bin)
                        else:
                            chosen = self.rng.choices(list(indices[mask]), k=self.samples_per_fail_per_bin)
                        batch.extend(chosen)
            yield batch

    def __iter__(self):
        # estima nº de batches por epoch
        """Iterate over the configured batches or observations."""
        total = len(self.dataset)
        num_batches = max(1, total // self.batch_size)

        for _ in range(num_batches):
            # elegir fallos (con o sin reemplazo según disponibilidad)
            if len(self.fail_ids) >= self.n_fails_per_batch:
                fails = self.rng.sample(self.fail_ids, self.n_fails_per_batch)
            else:
                fails = [self.rng.choice(self.fail_ids) for _ in range(self.n_fails_per_batch)]

            reference = int(self.dataset.uncensored[0])
            if reference in self.fail_ids and reference not in fails:
                fails[0] = reference
            start = self.rng.randrange(self.N)  # rota a quién das el +1 del resto
            batch = []

            for f in fails:
                ks = [self.base_k] * self.N
                for r in range(self.rem):
                    ks[(start + r) % self.N] += 1

                # muestreo por bin sin recomputar máscaras
                for b in range(self.N):
                    pool = self.fail_to_bin.get((f, b), [])
                    k = ks[b]
                    if k <= 0: 
                        continue
                    n = len(pool)
                    if n >= k:
                        chosen = self.rng.sample(pool, k)
                    elif n > 0:
                        # con reemplazo sólo lo imprescindible
                        chosen = [self.rng.choice(pool) for _ in range(k)]
                    else:
                        # bin vacío: pedir prestado al resto de bins del mismo fallo
                        # (rápido: junta referencias ya precomputadas)
                        all_pool = []
                        for bb in range(self.N):
                            all_pool.extend(self.fail_to_bin.get((f, bb), []))
                        if len(all_pool) == 0:
                            continue
                        chosen = [self.rng.choice(all_pool) for _ in range(k)]
                    batch.extend(chosen)

            # ajustar a batch_size y barajar
            if len(batch) > self.batch_size:
                batch = self.rng.sample(batch, self.batch_size)
            elif len(batch) < self.batch_size and len(batch) > 0:
                batch += self.rng.choices(batch, k=self.batch_size - len(batch))

            self.rng.shuffle(batch)
            yield batch


    def __len__(self):
        # Número de batches aproximado
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return max(1, len(self.dataset) // self.batch_size)

# ------------------------
# Builders de loaders
# ------------------------
class InsufficientTrainingTrajectories(ValueError):
    """The distinct trajectory pools required by the transport objective are
    absent.
    """


def preprocessing_proposal(
    x_train, y_train,
    x_val, y_val,
    x_test, y_test,
    batch_size: int = 256,
    batch_size_regress: int = 256,
    seed: int = 42, censored_prop=None, batch_size_pairs=256, max_trajectories=10
):
    """Prepare ranking, transport and supervised loader streams.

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
        Positive number of examples per batch. Default is ``256``.
    batch_size_regress : int
        Positive batch size for supervised or pair-training samples,
        respectively. Default is ``256``.
    seed : int
        Random seed. Pass None where supported to leave global random state
        unchanged. Default is ``42``.
    censored_prop : float or None
        Fraction of eligible trajectories selected for censoring, normally in
        [0, 1]. Default is ``None``.
    batch_size_pairs : int
        Positive batch size for supervised or pair-training samples,
        respectively. Default is ``256``.
    max_trajectories : int
        Maximum number of trajectories retained in the relevant sampling pool.
        Default is ``10``.
    """
    # Calcular max_rul global


    x_train_idx = np.flatnonzero([np.asarray(y).reshape(-1)[-1] <= 1 for y in y_train])
    if not x_train_idx.size:
        raise ValueError("Proposal requires at least one complete training engine")

    x_train_regress = list(np.asarray(x_train, dtype=object)[x_train_idx])
    y_train_regress = list(np.asarray(y_train, dtype=object)[x_train_idx])


    x_train_pre = [x_train[i] for i in range(len(x_train)) ]
 
    train_loader_regress, valid_loader_regress, test_loader_regress, mtbf = build_regression_dataset(x_train_regress, y_train_regress, x_val, y_val, x_test, y_test, batch_size=batch_size) 

    # -----------------
    # Dataset contraste (usa mismos datos pero collate igual)
    # -----------------
    #mtbf = max_rul

    train_pre = CyclesDataset(x_train_pre, normalize=True, mtbf=None, uncensored=x_train_idx)
    val_pre   = CyclesDataset(x_val,   normalize=True, mtbf=None, uncensored=x_train_idx)
    train_cycle_scale = max(len(run) for run in x_train_pre)
    test_pre  = CyclesDataset(x_test, normalize=True, mtbf=train_cycle_scale, uncensored=x_train_idx)

    # The terminal test loader has one window per engine. Batch composition
    # depends exclusively on training engines.
    n_fails_per_batch = min(max_trajectories, len(x_train_pre))
    if n_fails_per_batch < 3:
        raise InsufficientTrainingTrajectories("Conditional transport requires at least three distinct training trajectories")
    n_samples_per_batch = int(batch_size_pairs/n_fails_per_batch)

    sampler = BalancedFailSampler(train_pre, samples_per_fail=n_samples_per_batch, n_fails_per_batch=n_fails_per_batch, seed=seed, mtbf=mtbf)
    train_loader_pre = DataLoader(train_pre, batch_sampler=sampler, collate_fn=collate_with_mask)
    val_loader_pre   = DataLoader(val_pre,   batch_size=batch_size_pairs,
                                  shuffle=False, collate_fn=collate_with_mask)
    test_loader_pre  = DataLoader(test_pre,  batch_size=batch_size_pairs,
                                  shuffle=False, collate_fn=collate_with_mask)

    return (train_loader_pre, train_loader_regress), \
           (val_loader_pre,   valid_loader_regress), \
           (test_loader_pre,  test_loader_regress), \
           mtbf


def build_tuplets_stratified(n, fids, idx, cycles, n_tuplets=10, generator=None):
    """Sample tuplets across the progression of degradation.

    Parameters
    ----------
    n : int
        tamaño de cada tuplet (n elementos).
    fids : object
        [N] tensor con IDs de fallo.
    idx : int
        [N] tensor con índices originales.
    cycles : object
        [N] tensor con los ciclos normalizados o brutos.
    n_tuplets : int
        número de tuplets por fallo. Default is ``10``.
    generator : torch.nn.Module or None
        generador para reproducibilidad. Default is ``None``.

    Returns
    -------
    tuple
        list: lista de lista de tuplets por fallo [[ [a,b,c,...], [d,e,f,...],
        ...], [...], ...]
    """
    all_tuplets = []
    uniq_fids = torch.unique(fids)

    for f in uniq_fids:
        mask_f = fids == f
        f_idx = idx[mask_f]
        f_cycles = cycles[mask_f]

        if f_idx.numel() < n:
            continue

        # Binning UNA sola vez
        if torch.allclose(f_cycles.min(), f_cycles.max()):
            bins_idx = [f_idx for _ in range(n)]
        else:
            bins = torch.linspace(
                f_cycles.min().item(), f_cycles.max().item(), n + 1, device=f_cycles.device
            )
            bin_id = (f_cycles[:, None] > bins[None, 1:-1]).long().sum(dim=1)
            bins_idx = [f_idx[bin_id == i] for i in range(n)]

        tuplets_f = []

        for _ in range(n_tuplets):
            tuplet = []
            for i in range(n):
                candidates = bins_idx[i]
                if candidates.numel() == 0:
                    candidates = f_idx
                rng = {} if generator is None else {"generator": generator}
                chosen = candidates[torch.randint(len(candidates), (1,), **rng).item()]
                tuplet.append(chosen.item())
            tuplets_f.append(tuplet)

        all_tuplets.append(tuplets_f)

    return all_tuplets

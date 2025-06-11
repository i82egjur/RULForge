

from typing import  Tuple
import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.utils import shuffle
from torch.utils.data import Dataset, DataLoader





def soed_decompose(window: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aplica la descomposición Series Odd-Even (SOED) a una ventana de series temporales.

    Args:
        window: array de forma (seq_len, n_features)

    Returns:
        Tuple de dos vistas (odd_view, even_view) cada una de forma (seq_len, n_features)
    """
    seq_len, n_feat = window.shape
    # Subseries impares (índices 0,2,4,...)
    odd = window[0:seq_len:2, :]
    # Subseries pares (1,3,5,...)
    even = window[1:seq_len:2, :]

    idx_full = np.arange(seq_len)
    idx_odd = np.arange(0, seq_len, 2)
    idx_even = np.arange(1, seq_len, 2)

    v_odd_interp = np.zeros_like(window)
    v_even_interp = np.zeros_like(window)
    for f in range(n_feat):
        v_odd_interp[:, f] = np.interp(idx_full, idx_odd, odd[:, f])
        v_even_interp[:, f] = np.interp(idx_full, idx_even, even[:, f])

    return v_odd_interp, v_even_interp


class SOEDDataset(Dataset):
    """
    Dataset contrastivo que genera pares de vistas SOED.

    Cada muestra es ((view1, view2), rul_label)
    """
    def __init__(self, windows: np.ndarray, ruls: np.ndarray):
        super().__init__()
        assert len(windows) == len(ruls), "Windows y RULs deben tener la misma longitud"
        self.windows = windows.astype(np.float32)
        self.ruls = ruls.astype(np.float32)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[Tuple[np.ndarray, np.ndarray], float]:
        w = self.windows[idx]
        rul = self.ruls[idx]
        # Generar dos vistas mediante SOED
        v1, v2 = soed_decompose(w)
        return (v1, v2), rul
    


def create_contrastive_loader(
    windows: np.ndarray,
    ruls: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Crea un DataLoader para entrenamiento contrastivo usando SOEDDataset.

    Args:
        windows:    np.ndarray (N, seq_len, n_features)
        ruls:       np.ndarray (N,)
        batch_size: tamaño de batch
        shuffle:    si True baraja los ejemplos cada época
        num_workers: número de procesos para la carga
        pin_memory:  si True acelera transferencias a GPU

    Returns:
        DataLoader que itera sobre ((v1, v2), rul) batches.
    """
    # 1) Construye el Dataset que aplica SOED a cada ventana
    ds = SOEDDataset(windows, ruls)

    # 2) Envuélvelo en un DataLoader
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True)
    return loader


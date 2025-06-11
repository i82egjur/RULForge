import numpy as np
import pandas as pd
import torch
from typing import Tuple, List
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.signal import butter, filtfilt
import math

# =============================
# Helper functions for signals
# =============================

def filter_signal(signals: np.ndarray,
                  cutoff: float,
                  fs: float = 1.0,
                  order: int = 4) -> np.ndarray:
    """
    Apply a Butterworth low-pass filter to each sensor channel.
    """
    nyq = fs / 2.0
    if cutoff <= 0 or cutoff >= nyq:
        return signals
    Wn = cutoff / nyq
    b, a = butter(order, Wn, btype='low')
    return filtfilt(b, a, signals, axis=0)


def remove_outliers(signals: np.ndarray,
                    z_thresh: float = 3.0) -> np.ndarray:
    """
    Clip values beyond z_thresh a la mediana de cada canal,
    evitando división por cero cuando std==0.
    """
    med = np.median(signals, axis=0)
    std = np.std(signals, axis=0)
    # Evitamos ceros en std para no dividir por cero:
    std_safe = np.where(std == 0, 1.0, std)

    # Cálculo de z-score protegido
    z = (signals - med) / std_safe

    out = signals.copy()
    mask = np.abs(z) > z_thresh
    # Para cada outlier, ponemos la mediana del canal
    out[mask] = np.take(med, np.where(mask)[1])
    return out


def downsample_sequence(signals: np.ndarray,
                        factor: int) -> np.ndarray:
    return signals if factor <= 1 else signals[::factor]


def power_label(length: int,
                alpha: float) -> np.ndarray:
    t = np.arange(length, dtype=float)
    return - (t**alpha) / (length**alpha) + 1

# =============================
# Dataset and DataLoader logic
# =============================

class TimeSeriesDataset(Dataset):
    def __init__(self,
                 sequences: List[np.ndarray],
                 labels: List[np.ndarray]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.sequences[idx]).float()
        h = torch.from_numpy(self.labels[idx]).float()
        return x, h


def collate_batch(batch, pad_value: float = 0.0):
    seqs, labs = zip(*batch)
    lengths = [s.size(0) for s in seqs]
    T_max = max(lengths)
    F = seqs[0].size(1)
    B = len(seqs)

    x_padded = torch.full((B, T_max, F), pad_value)
    h_padded = torch.full((B, T_max), pad_value)
    mask = torch.zeros((B, T_max), dtype=torch.bool)

    for i, (seq, lab) in enumerate(zip(seqs, labs)):
        L = seq.size(0)
        x_padded[i, :L, :] = seq
        h_padded[i, :L] = lab
        mask[i, :L] = True

    return x_padded, h_padded, mask


def create_dataloader(sequences: List[np.ndarray],
                      labels: List[np.ndarray],
                      batch_size: int,
                      shuffle: bool = True) -> DataLoader:
    dataset = TimeSeriesDataset(sequences, labels)
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=shuffle,
                      collate_fn=collate_batch)


def split_train_val(x: List[np.ndarray],
                    y: List[np.ndarray],
                    val_ratio: float = 0.2,
                    seed: int = 42):
    dataset = TimeSeriesDataset(x, y)
    n_total = len(dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val
    train_set, val_set = random_split(dataset,
                                     [n_train, n_val],
                                     generator=torch.Generator().manual_seed(seed))
    x_train = [train_set[i][0].numpy() for i in range(len(train_set))]
    y_train = [train_set[i][1].numpy() for i in range(len(train_set))]
    x_val = [val_set[i][0].numpy() for i in range(len(val_set))]
    y_val = [val_set[i][1].numpy() for i in range(len(val_set))]
    return x_train, y_train, x_val, y_val

# =============================
# =============================
# Preprocessing with train-fit normalization (MinMaxScaler)
# =============================

from sklearn.preprocessing import MinMaxScaler

def preprocess_dataset_signals(df: pd.DataFrame,
                               fail_unit: str,
                               cycles_col: str,
                               cutoff: float,
                               z_thresh: float,
                               downsample_factor: int
                              ) -> List[np.ndarray]:
    """
    Apply filter, outlier removal, and downsampling per unit.
    Returns raw sequences (not normalized).
    """
    units = df[fail_unit].unique()
    sequences = []
    for unit in units:
        sub = df[df[fail_unit] == unit].sort_values(cycles_col)
        sig = sub.drop(columns=[fail_unit, cycles_col]).values
        sig = filter_signal(sig, cutoff)
       
        sig = remove_outliers(sig, z_thresh)
       
        sig = downsample_sequence(sig, downsample_factor)
   
        sequences.append(sig)
   
    return sequences


def fit_minmax_scaler(seqs: List[np.ndarray]) -> MinMaxScaler:
    """
    Fit a MinMaxScaler on concatenated train sequences.
    Returns fitted scaler.
    """
    scaler = MinMaxScaler()
    all_data = np.vstack(seqs)
    scaler.fit(all_data)
    return scaler


def apply_minmax_scaler(seqs: List[np.ndarray],
                        scaler: MinMaxScaler) -> List[np.ndarray]:
    """
    Apply MinMaxScaler to each sequence.
    """
    return [scaler.transform(seq) for seq in seqs]


def preprocess_data_similarity(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    batch_size: int,
    z_thresh: float,
    alpha: float,
    max_instances: int = 2e6,
    val_ratio: float = 0.2,
    seed: int = 42,
    fail_unit: str = 'unit',
    cycles_col: str = 'cycle'
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Full pipeline with MinMaxScaler:
      1) Compute downsample_factor by capping total cycles
      2) Preprocess raw signals (filter, outlier, downsample)
      3) Fit MinMaxScaler on train signals and apply to train/test
      4) Generate power labels
      5) Split train/val and create DataLoaders for train, val, test
    """
    # 1) Determine downsample factor
    counts = X_train.groupby(fail_unit)[cycles_col].nunique().values
    factor = int(math.ceil(counts.sum() / max_instances))
    downsample_factor = max(1, factor)
    cutoff = 0.5 / downsample_factor

    # 2) Raw signal preprocessing
    seqs_train_raw = preprocess_dataset_signals(
        X_train, fail_unit, cycles_col,
        cutoff, z_thresh, downsample_factor
    )
    seqs_test_raw = preprocess_dataset_signals(
        X_test, fail_unit, cycles_col,
        cutoff, z_thresh, downsample_factor
    )

    # 3) Fit and apply MinMaxScaler
    scaler = fit_minmax_scaler(seqs_train_raw)
    seqs_train = apply_minmax_scaler(seqs_train_raw, scaler)
    seqs_test = apply_minmax_scaler(seqs_test_raw, scaler)

    # 4) Generate labels
    labs_train = [power_label(len(s), alpha) for s in seqs_train]
    labs_test = [power_label(len(s), alpha) for s in seqs_test]

    # 5) Split train into train/val
    x_train, y_train, x_val, y_val = split_train_val(
        seqs_train, labs_train, val_ratio, seed
    )

    # DataLoaders
    train_loader = create_dataloader(x_train, y_train, batch_size, True)
    val_loader = create_dataloader(x_val, y_val, batch_size, False)
    test_loader = create_dataloader(seqs_test, labs_test, batch_size, False)

    return train_loader, val_loader, test_loader

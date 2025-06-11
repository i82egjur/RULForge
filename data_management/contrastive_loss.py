

import random
import pandas as pd
from typing import List, Tuple, Optional
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
from typing import List, Tuple, Optional
from scipy.stats import kurtosis, skew
from sklearn.utils import shuffle
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from data_management.soed_augmentation import create_contrastive_loader





def filter_features(
    df: pd.DataFrame, 
    nan_thresh: float = 0.7, 
    var_thresh: float = 1e-5
) -> pd.DataFrame:
    """Elimina columnas con > nan_thresh NaNs o varianza < var_thresh."""
    keep_nan = df.columns[df.isna().mean() <= nan_thresh]
    df = df[keep_nan]
    keep_var = df.columns[df.var() >= var_thresh]
    return df[keep_var]

def impute_missing(
    df: pd.DataFrame, 
    unit_col: str, 
    cycle_col: str
) -> pd.DataFrame:
    """Forward/backward fill por unidad, luego fillna con media global."""
    df_imp = df.copy()
    global_means = df_imp.mean()
    for unit, grp in df_imp.groupby(unit_col):
        idx = grp.index
        df_imp.loc[idx] = grp.ffill().bfill()
    return df_imp.fillna(global_means)



def compute_scaler(
    train_feats: np.ndarray, feature_range=None
) -> Tuple[np.ndarray, np.ndarray]:
    scaler = MinMaxScaler(feature_range=feature_range)
    scaler.fit(train_feats)
    
    return scaler

def apply_scaler(
    feats: np.ndarray, 
    scaler: Tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """Escala a [-1,1]."""
    return scaler.transform(feats)

class ContrastiveDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        x_i, x_j, delta = self.pairs[idx]
        return (
            torch.tensor(x_i, dtype=torch.float32),
            torch.tensor(x_j, dtype=torch.float32),
            torch.tensor(delta, dtype=torch.float32),
        )


class RULDataset(Dataset):
    def __init__(self, windows, ruls):
        self.windows = windows
        self.ruls = ruls

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.windows[idx], dtype=torch.float32),
            torch.tensor(self.ruls[idx], dtype=torch.float32)
        )

def build_anchor_windows(
    df: pd.DataFrame,
    y: pd.Series,
    unit_col: str,
    cycle_col: str,
    window_size: int,
    feat_idx: List[int],
    scaler: Tuple[np.ndarray, np.ndarray],
    units: Optional[List] = None,
    return_windows_ruls: bool = False
):
    """
    Construye ventanas etiquetadas y opcionalmente devuelve ruls.
    """
    windows, ruls = [], []
    df_copy = df.copy()
    df_copy['RUL'] = y.values
    target_units = units if units is not None else df_copy[unit_col].unique()
    for u in target_units:
        grp = df_copy[df_copy[unit_col] == u]
        data = grp.drop(columns=[unit_col, cycle_col, 'RUL']).values
        rul_vals = grp['RUL'].values
        n, _ = data.shape
        for i in range(n - window_size + 1):
            w = data[i:i+window_size][:, feat_idx]
            w_scaled = apply_scaler(w.mean(axis=0).reshape(1, -1), scaler).flatten()
            windows.append(w_scaled)
            ruls.append(rul_vals[i+window_size-1])
    if return_windows_ruls:
        return np.array(windows), np.array(ruls)
    return np.array(windows), ruls


def split_pairs(
    pairs: List, 
    train_frac: float = 0.8
) -> Tuple[List, List]:
    """
    Mezcla y divide en train/val.
    """
    ps = shuffle(pairs)
    split = int(train_frac * len(ps))
    return ps[:split], ps[split:]

def create_data_loaders(
    anchor_windows,
    anchor_ruls,
    val_windows,
    val_ruls,
    test_windows,
    test_ruls,
    batch_size: int = 64
):
    """
    Construye DataLoaders para:
      - train contrastivo (train_pairs)
      - val   contrastivo (val_pairs)
      - test RUL (test_windows, test_ruls)
    El anchor_windows / anchor_ruls se usan externamente en train_contrastive.
    """
    val_ds     = RULDataset(val_windows, val_ruls)
    val_loader = DataLoader(val_ds,    batch_size=batch_size, shuffle=False)


    train_ds     = RULDataset(anchor_windows, anchor_ruls)
    train_loader = DataLoader(train_ds,    batch_size=batch_size, shuffle=False)
    # Dataset de RUL para test
    test_ds     = RULDataset(test_windows, test_ruls)
    test_loader = DataLoader(test_ds,    batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def build_cmapss_windows(
    df: pd.DataFrame,
    y: pd.Series,
    unit_col: str,
    cycle_col: str,
    window_size: int,
    feature_cols: List[str],
    scaler, scaler_RUL=None,
    units: Optional[List] = None,
    return_windows_ruls: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Ahora devuelve arrays de forma (n_windows, window_size, n_features)
    en lugar de (n_windows, n_features).
    """
    windows, ruls = [], []
    df_copy = df.copy()
    df_copy['RUL'] = y.values

    if scaler_RUL is not None:
        df_copy['RUL'] = scaler_RUL.transform(df_copy[['RUL']]).flatten()

    target_units = units if units is not None else df_copy[unit_col].unique()
    print(target_units)
    for u in target_units:
        grp = df_copy[df_copy[unit_col] == u]
        data = grp[feature_cols].values         # (T, n_features)
        rul_vals = grp['RUL'].values

        n, f = data.shape
        for i in range(n - (window_size)):
            w = data[i:i+window_size]          # (window_size, n_features)
            w_scaled = scaler.transform(w)
            windows.append(w_scaled)
            ruls.append(rul_vals[i+window_size])
      
    windows = np.stack(windows)                # (n_windows, window_size, n_features)
 
    return windows, np.array(ruls)


def preprocess_contrastive_loss(
    X_train, y_train, X_test, y_test,
    n_timestamps, fail_unit, cycles_col
    ):

    # 2) Filtrado e imputación
    X_train_clean = filter_features(X_train)
    X_test_clean  = filter_features(X_test)
    X_train_imp   = impute_missing(X_train_clean, fail_unit, cycles_col)
    X_test_imp    = impute_missing(X_test_clean,  fail_unit, cycles_col)

    # Detectamos número de features reales
    all_cols      = list(X_train_imp.columns)
    sensor_cols   = [c for c in all_cols if c not in {fail_unit, cycles_col}]
    n_features    = len(sensor_cols)

    if n_features > 10:
   
        scaler = compute_scaler(X_train_imp[sensor_cols], feature_range=(0, 1))
        X_train["RUL"] = y_train
       

        scaler_RUL = compute_scaler(X_train[["RUL"]], feature_range=(0,1))
        units = X_train[fail_unit].unique()
        len_units = len(X_train[fail_unit].unique())
        train_units = units[:int(len_units*0.7)]
        val_units = units[int(len_units*0.7):]


        anchor_windows, anchor_ruls = build_cmapss_windows(
            X_train_imp, y_train,
            unit_col=fail_unit, cycle_col=cycles_col,
            window_size=n_timestamps,
            feature_cols=sensor_cols,
            scaler=scaler, scaler_RUL=scaler_RUL
        )  

        anchor_windows, val_anchor_windows, anchor_ruls, val_anchor_ruls = train_test_split(
                anchor_windows, anchor_ruls,
                test_size=0.7,
                random_state=42
            )
        

        val_anchor_windows, val_anchor_ruls = build_cmapss_windows(
            X_train_imp, y_train,
            unit_col=fail_unit, cycle_col=cycles_col,
            window_size=n_timestamps,
            feature_cols=sensor_cols,
            scaler=scaler, scaler_RUL=scaler_RUL
        )  

        test_windows, test_ruls = build_cmapss_windows(
            X_test_imp, y_test,
            unit_col=fail_unit, cycle_col=cycles_col,
            window_size=n_timestamps,
            feature_cols=sensor_cols,
            scaler=scaler,scaler_RUL=scaler_RUL
        )

    train_contrastive_loader = create_contrastive_loader(
            windows=anchor_windows,
            ruls=anchor_ruls,
            batch_size=128,
            num_workers=4
        )

    # 3. DataLoader contrastivo de validación
    val_contrastive_loader = create_contrastive_loader(
        windows=val_anchor_windows,
        ruls=val_anchor_ruls,
        batch_size=128,
        num_workers=4
    )



    train_loader, val_loader, test_loader = create_data_loaders(
        anchor_windows, anchor_ruls,
        val_anchor_windows, val_anchor_ruls,
        test_windows, test_ruls,
        batch_size=128
    )
    
    return (train_loader, train_contrastive_loader), (val_loader, val_contrastive_loader), test_loader, scaler_RUL
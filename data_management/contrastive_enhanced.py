

import random
import pandas as pd
from typing import List, Tuple, Optional
import warnings

import numpy as np
import pandas as pd
import random
from typing import List, Tuple, Optional
from scipy.stats import kurtosis, skew
from sklearn.utils import shuffle
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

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
        idx = grp.sort_values(cycle_col).index
        df_imp.loc[idx] = grp.sort_values(cycle_col).ffill().bfill()
    return df_imp.fillna(global_means)

def extract_statistical_features(
    df: pd.DataFrame, 
    window_size: int, 
    cycle_col: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrae 13 features estadísticas en ventanas deslizantes.
    Devuelve:
      windows_feats: (n_windows, 13)
      windows_cycles: ciclo final de cada ventana
    """
    feats_list = []
    cycles_list = []
    for unit, grp in df.groupby(df.columns.difference([cycle_col])[0]):
        grp_sorted = grp.sort_values(cycle_col)
        data = grp_sorted.drop(columns=[cycle_col]).values
        cycles = grp_sorted[cycle_col].values
        N, _ = data.shape
        for i in range(N - window_size + 1):
            w = data[i:i+window_size]
            cycles_list.append(cycles[i+window_size-1])
            F1 = w.max(axis=0)
       
            F2 = w.min(axis=0)
            F3 = w.mean(axis=0)
            F4 = F1 - F2
            F5 = np.mean(np.abs(w), axis=0)
            F6 = w.var(axis=0)
            F7 = w.std(axis=0)
            F8 = kurtosis(w, axis=0, fisher=False)
            F9 = skew(w, axis=0)
            F8 = np.nan_to_num(F8, nan=0.0)
            F9 = np.nan_to_num(F9, nan=0.0)
            F10 = np.sqrt(np.mean(w**2, axis=0))
            F11 = F1 / F10
            F12 = F1 / F5
            F13 = F1 / np.sqrt(np.mean(np.sqrt(np.abs(w))**2, axis=0))
         
            feats = np.vstack([F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13]).T
            feats_list.append(feats.mean(axis=1))
    return np.array(feats_list), np.array(cycles_list)

def select_features_by_cri(
    feats: np.ndarray, 
    cycles: np.ndarray, 
    threshold: float = 0.3
) -> List[int]:
    """
    Selecciona features por Cri = 0.5*(monotonicidad + correlación).
    """
    order = np.argsort(cycles)
    F = feats[order]
    T, n_feat = F.shape
    sel = []
    t_idx = np.arange(T)
    for j in range(n_feat):
        vec = F[:, j]
        diffs = np.diff(vec)
        mon = abs((diffs > 0).sum() - (diffs < 0).sum()) / (T - 1)
        corr = abs(np.corrcoef(vec, t_idx)[0,1])
        cri = 0.5 * (mon + corr)
        if cri >= threshold:
            sel.append(j)
    return sel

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
        grp = df_copy[df_copy[unit_col] == u].sort_values(cycle_col)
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

def build_unlabeled_windows(
    df: pd.DataFrame,
    unit_col: str,
    window_size: int,
    feat_idx: List[int],
    scaler: Tuple[np.ndarray, np.ndarray],
    units: Optional[List] = None
):
    """
    Construye ventanas sin RUL para unidades unlabeled.
    """
    windows = {}
    target_units = units if units is not None else df[unit_col].unique()
    for u in target_units:
        grp = df[df[unit_col] == u]
        data = grp.drop(columns=[unit_col]).values
        n, _ = data.shape
        windows[u] = []
        for i in range(n - window_size + 1):
            w = data[i:i+window_size][:, feat_idx]
            w_scaled = apply_scaler(w.mean(axis=0).reshape(1, -1), scaler).flatten()
            windows[u].append(w_scaled)
    return windows

def create_contrastive_pairs(
    unlabeled_windows: dict
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """
    Para cada unidad, genera todos los pares (i<j) y su delta=j-i.
    """
    pairs = []
    for unit, W in unlabeled_windows.items():
        N = len(W)
        for i in range(N-1):
            for j in range(i+1, N):
                pairs.append((W[i], W[j], j - i))
    return pairs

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
    train_pairs,
    val_pairs,
    anchor_windows,
    anchor_ruls,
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

    # Dataset de pares contrastivos
    train_ds = ContrastiveDataset(train_pairs)
    val_ds   = ContrastiveDataset(val_pairs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    train_loader.anchor_windows = torch.tensor(anchor_windows, dtype=torch.float32)
    train_loader.anchor_ruls    = torch.tensor(anchor_ruls,    dtype=torch.float32)


    # Dataset de RUL para test
    test_ds     = RULDataset(test_windows, test_ruls)
    test_loader = DataLoader(test_ds,    batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

def select_instances(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    fail_unit: str,
    rul_col: str = "RUL",
    num_labeled: int = 1,
    num_unlabeled: int = 5,
    random_seed: int = 42
) -> Tuple[List, List, List]:
    """
    Selecciona:
      - `labeled_units`: unidades con RUL mínimo == 0 (o, si todas llegan a 0, toma num_labeled aleatorias)
      - `unlabeled_units`: resto de unidades de train (limitado a num_unlabeled si procede)
      - `test_units`: todas las unidades en X_test[fail_unit]
    """

    if random_seed is not None:
        random.seed(random_seed)

    # 1) Construyo un df de train que tenga ambas columnas: fail_unit + RUL
    df_train = X_train.copy()
    df_train[rul_col] = y_train.values  # asumo misma longitud y orden

    # 2) Listado de unidades en train/test
    train_units = df_train[fail_unit].unique().tolist()
    test_units  = X_test[fail_unit].unique().tolist()

    # 3) Calculo min RUL por unidad
    unit_min_rul = df_train.groupby(fail_unit)[rul_col].min()



    # 4) ¿Todas llegan a fallo?
    all_fail = (unit_min_rul == 0).all()

    if all_fail:
        # ➤ Caso C-MAPSS: todas fallan, elijo aleatoriamente
        labeled_units = random.sample(train_units, num_labeled)
        remaining = [u for u in train_units if u not in labeled_units]
        unlabeled_units = random.sample(remaining, min(num_unlabeled, len(remaining)))
    else:
        # ➤ Caso general: etiquetadas = min_rul == 0
        labeled_units = unit_min_rul[unit_min_rul == 0].index.tolist()
        candidates      = [u for u in train_units if u not in labeled_units]
        unlabeled_units = random.sample(candidates, min(num_unlabeled, len(candidates)))

    return labeled_units, unlabeled_units, test_units

def create_contrastive_pairs_subsampled(
    unlabeled_windows: dict,
    max_delta: int = 10,
    max_pairs_per_unit: Optional[int] = None, scaler_RUL=None
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    pairs = []
    for unit, W in unlabeled_windows.items():
        N = len(W)
        local_pairs = []
        for i in range(0, N - 1, 10):
            #for j in range(i + 1, min(i + max_delta + 1, N)):
            for j in range(i + 1, N, 10):
                delta_rul = j-i
                if scaler_RUL is not None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=UserWarning)
                        delta_rul = scaler_RUL.transform([[delta_rul]]).flatten()[0]

                local_pairs.append((W[i], W[j], delta_rul))

        #if max_pairs_per_unit and len(local_pairs) > max_pairs_per_unit:
        #    local_pairs = random.sample(local_pairs, max_pairs_per_unit)
        pairs.extend(local_pairs)
    return pairs


def build_cmapss_windows(
    df: pd.DataFrame,
    y: pd.Series,
    unit_col: str,
    cycle_col: str,
    window_size: int,
    feature_cols: List[str],
    scaler: Tuple[np.ndarray, np.ndarray], scaler_RUL=None,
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
    for u in target_units:
        grp = df_copy[df_copy[unit_col] == u].sort_values(cycle_col)
        data = grp[feature_cols].values         # (T, n_features)
        rul_vals = grp['RUL'].values

        n, f = data.shape
        for i in range(n - (window_size + 1)):
            w = data[i:i+window_size]          # (window_size, n_features)
            w_scaled = scaler.transform(w)
            windows.append(w_scaled)
            ruls.append(rul_vals[i+window_size])
      
    windows = np.stack(windows)                # (n_windows, window_size, n_features)
    if return_windows_ruls:
        return windows, np.array(ruls)
    return windows, np.array(ruls)

def build_cmapss_unlabeled(
    df: pd.DataFrame,
    unit_col: str,
    window_size: int,
    feature_cols: List[str],
    scaler, cycles_col=None,
    units: List = None
) -> dict:
    """
    Mismo cambio: devolvemos secuencias escaladas (seq_len, n_features).
    """
    windows = {}
    for u in units:
        grp = df[df[unit_col] == u].sort_values(by=cycles_col)
        data = grp[feature_cols].values  # (T, n_features)
        n, f = data.shape
        seqs = []
        for i in range(n - (window_size + 1)):
            w = data[i:i+window_size]    # (window_size, n_features)
            w_scaled = scaler.transform(w)
            seqs.append(w_scaled)
        windows[u] = np.stack(seqs)     # (n_seqs, window_size, n_features)
    return windows

def preprocess_contrastive(
    X_train, y_train, X_test, y_test,
    n_timestamps, fail_unit, cycles_col
):
    """
    Si hay >10 features (excluyendo fail_unit y cycles_col), 
    hace sliding windows crudas en lugar de extracción estadística.
    """
    # 1) Selección de unidades
    labeled_units, unlabeled_units, test_units = select_instances(
        X_train, y_train, X_test,
        fail_unit=fail_unit,
        rul_col="RUL",
        num_labeled=1,
        num_unlabeled=20,
        random_seed=42
    )
 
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
   
        scaler = compute_scaler(X_train_imp.loc[X_train_imp[fail_unit].isin(labeled_units + unlabeled_units), sensor_cols], feature_range=(-1, 1))
        X_train["RUL"] = y_train
        scaler_RUL = compute_scaler(X_train.loc[X_train_imp[fail_unit].isin(labeled_units + unlabeled_units), ["RUL"]], feature_range=(0,1))
        # 4a) Construcción de ventanas crudas y RULs de anclas
        anchor_windows, anchor_ruls = build_cmapss_windows(
            X_train_imp, y_train,
            unit_col=fail_unit, cycle_col=cycles_col,
            window_size=n_timestamps,
            feature_cols=sensor_cols,
            scaler=scaler, scaler_RUL=scaler_RUL,
            units=labeled_units 
        )  

   
        # 5a) Ventanas crudas unlabeled
        unlabeled_windows = build_cmapss_unlabeled(
            X_train_imp,
            unit_col=fail_unit,
            window_size=n_timestamps,
            feature_cols=sensor_cols,
            scaler=scaler,
            units=unlabeled_units, cycles_col=cycles_col
        )
     
        # 6a) Test
        test_windows, test_ruls = build_cmapss_windows(
            X_test_imp, y_test,
            unit_col=fail_unit, cycle_col=cycles_col,
            window_size=n_timestamps,
            feature_cols=sensor_cols,
            scaler=scaler,scaler_RUL=scaler_RUL,
            units=test_units
        )

    else:
        # --- MODO ESTADÍSTICO (p.ej. rodamientos) ---
        # 3b) Extracción de features
        train_feats, train_cycles = extract_statistical_features(
            X_train_imp, window_size=n_timestamps, cycle_col=cycles_col
        )
        test_feats, test_cycles = extract_statistical_features(
            X_test_imp,  window_size=n_timestamps, cycle_col=cycles_col
        )

        # 4b) Selección por Cri
        feat_idx = select_features_by_cri(train_feats, train_cycles, threshold=0.3)

        # 5b) Normalización
        scaler       = compute_scaler(train_feats[:, feat_idx], feature_range=(-1,1))
        train_scaled = apply_scaler(train_feats[:, feat_idx], scaler)
        test_scaled  = apply_scaler(test_feats[:,  feat_idx], scaler)

        # 6b) Ventanas “ancla”
        anchor_windows, anchor_ruls = build_anchor_windows(
            X_train_imp, y_train, fail_unit, cycles_col,
            window_size=n_timestamps,
            feat_idx=feat_idx,
            scaler=scaler,
            units=labeled_units
        )
        # 7b) Ventanas non‐label
        unlabeled_windows = build_unlabeled_windows(
            X_train_imp, fail_unit,
            window_size=n_timestamps,
            feat_idx=feat_idx,
            scaler=scaler,
            units=unlabeled_units
        )
        # 8b) Test
        test_windows, test_ruls = build_anchor_windows(
            X_test_imp, y_test, fail_unit, cycles_col,
            window_size=n_timestamps,
            feat_idx=feat_idx,
            scaler=scaler,
            units=test_units,
            return_windows_ruls=True
        )

    # --- Común: pares contrastivos, split y DataLoaders ---
    contrastive_pairs = create_contrastive_pairs(unlabeled_windows)
    contrastive_pairs = create_contrastive_pairs_subsampled(
        unlabeled_windows,
        max_delta=None,
        max_pairs_per_unit=None, scaler_RUL=scaler_RUL
    )
    train_pairs, val_pairs = split_pairs(contrastive_pairs, train_frac=0.8)
    train_loader, val_loader, test_loader = create_data_loaders(
        train_pairs, val_pairs,
        anchor_windows, anchor_ruls,
        test_windows, test_ruls,
        batch_size=64
    )

    return train_loader, val_loader, test_loader, scaler_RUL
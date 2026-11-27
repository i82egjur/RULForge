"""Reader and signal preparation for PHM 2010 milling cuts."""
import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
from rulforge.data import reader_utils as utils
from rulforge.data.readers import scaling
from rulforge.data.readers.data_root import get_data_root
from rulforge.data.readers.abstract import AbstractReader

def fix_sequence_length(seq, seq_len):
    """Pad or crop a milling signal to a fixed time axis.

    Parameters
    ----------
    seq : numpy.ndarray
        Floating signal of shape (steps, features).
    seq_len : int
        Number of time steps expected per sequence.
    """
    n_steps, n_features = seq.shape
    seq = np.array(seq, dtype=np.float32)

    # Caso 1: la secuencia es más larga → cortar
    if n_steps > seq_len:
        return seq[-seq_len:, :]   # usar las últimas (típico en RUL)
    
    # Caso 2: la secuencia es más corta → padding
    if n_steps < seq_len:
        pad = np.zeros((seq_len - n_steps, n_features))
        return np.vstack([pad, seq])
    
    return 


def clean_df(df, fail_units_col):

    """Compute clean df.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabular sensor measurements and associated trajectory columns.
    fail_units_col : str
        Column identifying failure units.
    """
    return utils.filter_milling_measurements(df, 0.2, 3, interpolate=True)
from pathlib import Path
import re
import pandas as pd
import numpy as np
from scipy.signal import decimate

def downsample_cut(df: pd.DataFrame, factor: int = 10, use_fir: bool = False) -> pd.DataFrame:
    """Downsamples a raw milling signal (entire cut) from PHM2010 dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Original signal with shape [N_samples, 7 columns] Columns: Fx, Fy, Fz,
        Vx, Vy, Vz, AE.
    factor : int
        Downsampling factor. Example: factor=10 → 50 kHz → 5 kHz. Default is
        ``10``.
    use_fir : bool
        If True: use FIR filter (more stable, no phase distortion) If False:
        use IIR filter (faster). Default is ``False``.
    """

    cols = df.columns
    data = df.values.T  # shape (7, N)

    # decimate each channel independently
    data_ds = []
    for channel in data:
        ds = decimate(channel, factor, ftype='fir' if use_fir else 'iir', zero_phase=True)
        data_ds.append(ds)

    data_ds = np.vstack(data_ds).T  # back to shape (N_new, 7)

    return pd.DataFrame(data_ds, columns=cols)


def compute_rul_from_wear(df_wear: pd.DataFrame, threshold_um: float = 300.0) -> pd.DataFrame:
    """Calculate remaining wear allowance in micrometers from a tool wear
    threshold.

    Parameters
    ----------
    df_wear : pd.DataFrame
        Per-cut wear values in micrometers, with flute_1, flute_2 and flute_3
        columns.
    threshold_um : float
        Tool wear threshold in micrometers. Default is ``300.0``.

    Returns
    -------
    pandas.DataFrame
        Copy with VB_um, RUL_um and RUL_mm derived from the maximum wear at
        each cut.
    """

    df = df_wear.copy()

    # desgaste máximo del filo (criterio estándar)
    df["VB_um"] = df[["flute_1", "flute_2", "flute_3"]].max(axis=1)

    # cálculo del RUL (micrómetros)
    df["RUL_um"] = threshold_um - df["VB_um"]

    # conversión a mm
    df["RUL_mm"] = df["RUL_um"] / 1000.0

    return df


def tail_csv(path, n):
    """Compute tail csv.

    Parameters
    ----------
    path : str or path-like
        Filesystem path for the operation.
    n : int
        Number of items selected for the operation.
    """
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        end = f.tell()
        buffer = bytearray()
        lines = []

        # Leer hacia atrás hasta obtener n líneas
        for pos in range(end - 1, -1, -1):
            f.seek(pos)
            byte = f.read(1)
            if byte == b'\n':
                if buffer:
                    lines.append(buffer[::-1].decode("utf-8"))
                    buffer = bytearray()
                    if len(lines) == n:
                        break
            else:
                buffer.extend(byte)

        # Añadir última línea si no termina con salto de línea
        if buffer:
            lines.append(buffer[::-1].decode("utf-8"))

        return list(reversed(lines))

from concurrent.futures import ProcessPoolExecutor
def process_file(f):
    #df = pd.read_csv(f)
    """Process file.

    Parameters
    ----------
    f : str or path-like
        Input cut file path.
    """
    last_100 = tail_csv(f, 2500)
    df = pd.read_csv(pd.io.common.StringIO("\n".join(last_100)))

    #df = downsample_cut(df, factor=100)
    return df.values

def parallel_load_and_downsample(files_sorted, max_workers=None):
    """Compute parallel load and downsample.

    Parameters
    ----------
    files_sorted : sequence of path-like
        Input files in cut order.
    max_workers : int or None
        Maximum concurrent file readers. None uses the executor default.
        Default is ``None``.
    """
    xs = []
    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        for arr in exe.map(process_file, files_sorted):
            xs.append(arr)
    return xs

def load_CNC_milling(set="c1", seq_len=30):

    """Load cnc milling.

    Parameters
    ----------
    set : str
        PHM tool identifier used to select the cut and wear files. Default is
        ``'c1'``.
    seq_len : int
        Number of time steps expected per sequence. Default is ``30``.
    """
    set = f"c{set}"
    PATH_CNC = os.path.join(get_data_root(), "milling_nature", str(set))

    files = Path(os.path.join(PATH_CNC, set)).glob("*.csv")

    files_sorted = sorted(files, key=lambda f: int(re.findall(r"\d+", f.name)[-1]))
    xs = []
    xs = parallel_load_and_downsample(files_sorted, max_workers=8)


    if os.path.exists(PATH_CNC + f"/{set}_wear.csv"):
        fails = []
        dataset_info = pd.read_csv(PATH_CNC + f"/{set}_wear.csv")
        dataset_info = compute_rul_from_wear(dataset_info)

        if len(dataset_info) != len(xs):
            raise ValueError("Sensor files and wear labels are not aligned for {}".format(set))

        for f in dataset_info.index:
            fails.append(dataset_info.iloc[f]["RUL_um"])

    else:
        fails = None



    return xs, fails


class MillingPHM(AbstractReader):
    """Read cut-level PHM 2010 sensor measurements and tool wear targets.

    Parameters
    ----------
    fd : int
        Dataset subset or operating-condition identifier.
    window_size : int or None
        Positive number of time steps per sensor window, or the reader default
        where None is accepted. Default is ``None``.
    max_rul : int or None
        RUL scale or cap in dataset units, according to the component. Default
        is ``None``.
    percent_broken : float or None
        Fraction of degradation observed in truncated runs. Default is
        ``None``.
    percent_fail_runs : float or None
        Fraction of complete runs or their indices, according to the reader.
        Default is ``None``.
    truncate_val : bool
        Apply configured truncation to the validation split. Default is
        ``False``.
    run_split_dist : Dict[str, List[int]] or None
        Mapping from split names to ordered run identifiers. Default is
        ``None``.
    first_time_to_predict : List[int] or None
        First acquisition or time eligible for a prediction for the selected
        runs. Default is ``None``.
    norm_rul : bool
        Use the reader's normalized RUL convention. Default is ``False``.
    truncate_degraded_only : bool
        Apply truncation to the degrading segment only. Default is ``False``.
    """


    def __init__(
        self,
        fd,
        window_size: Optional[int] = None,
        max_rul: Optional[int] = None,
        percent_broken: Optional[float] = None,
        percent_fail_runs: Optional[float] = None,
        truncate_val: bool = False,
        run_split_dist: Optional[Dict[str, List[int]]] = None,
        first_time_to_predict: Optional[List[int]] = None,
        norm_rul: bool = False,
        truncate_degraded_only: bool = False,
    ) -> None:
        """See the class documentation for initialization parameters."""
        self.window_size = 30

        self._CNCMILLING_ROOT = os.path.join(get_data_root(), "CNC_milling", "")
        super().__init__(
            fd=fd,
            window_size=window_size,
            max_rul=max_rul,
            percent_broken=percent_broken,
            percent_fail_runs=percent_fail_runs,
            truncate_val=truncate_val,
            truncate_degraded_only=truncate_degraded_only,
        )

        if (first_time_to_predict is not None) and (max_rul is not None):
            raise ValueError(
                "CNCMillingReader no puede usar 'first_time_to_predict' y 'max_rul' a la vez."
            )

        self.first_time_to_predict = first_time_to_predict
        self.norm_rul = norm_rul
        self.run_split_dist = run_split_dist or {
            "dev": [1,2],  # primeras 9
            "val": [4],                      # 2 para validación
            "test": [6],        # 5 para test
        }

        self._preparator = CNCMillingPreparator(self._CNCMILLING_ROOT, self.run_split_dist, fd)

    @property
    def dataset_name(self) -> str:
        """Return the dataset name.

        Returns
        -------
        str
            Display name of the dataset.
        """
        return "cnc_milling"

    @property
    def fds(self) -> List[int]:
        """Return the available sub-dataset identifiers.

        Returns
        -------
        sequence
            Supported subset identifiers.
        """
        return [0]

    def prepare_data(self) -> None:
        """Prepare the files required to load dataset splits."""
        self._preparator.prepare_split("dev")
        self._preparator.prepare_split("val")
        self._preparator.prepare_split("test")

    def load_complete_split(
        self, split: str, alias: str = ""
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load feature windows and targets before applying trajectory truncation.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        alias : str
            Optional split alias used by the reader. Default is ``''``.

        Returns
        -------
        tuple of list
            Per-run sensor windows and their aligned RUL arrays, in split order.
        """
        features, targets = self._preparator.load_runs(split)



        return features, targets

    def default_window_size(self, fd: int) -> int:
        """Return the default window length for the dataset subset.

        Parameters
        ----------
        fd : int
            Dataset subset or operating-condition identifier.

        Returns
        -------
        int
            Window length in time steps.
        """
        return self.window_size if self.window_size is not None else 50


class CNCMillingPreparator:
    """Prepare and scale the requested CNC milling splits.

    Parameters
    ----------
    data_root : str
        Root directory containing dataset files or preparation outputs.
    run_split_dist : Dict[str, List[int]]
        Mapping from split names to ordered run identifiers.
    fd : int
        Dataset subset or operating-condition identifier.
    """
    def __init__(self, data_root: str, run_split_dist: Dict[str, List[int]], fd):
        """See the class documentation for initialization parameters."""
        self._data_root = data_root
        self.run_split_dist = run_split_dist
        self.set = fd

    def prepare_split(self, split: str) -> None:
        """Prepare the requested partition for loading.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        """
        if not os.path.exists(self._get_scaler_path()):
            features, _ = self.load_runs(split)
            flattened = [sequence for run in features for sequence in run]
            scaler = scaling.fit_scaler(flattened)
            self.scaler = scaler
            scaling.save_scaler(scaler, self._get_scaler_path())
        else:
            self.scaler = scaling.load_scaler(self._get_scaler_path())
            features, _ = self.load_runs(split)


    def load_runs(self, split: str, scaler=None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load the runs assigned to the requested split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        scaler : object or None
            Fitted scaler with a transform method, or None where fitting is
            supported. Default is ``None``.
        """
        runs = []
        labels = []
        for unit in self.run_split_dist[split]:
            print(split, unit)
            xs, label = load_CNC_milling(unit)
            xs = [fix_sequence_length(seq, 30) for seq in xs]
            runs.append(xs)
            labels.append(label)
        return runs, labels

    def _get_scaler_path(self) -> str:
        return os.path.join(self._data_root, "scaler_cnc_milling.pkl")

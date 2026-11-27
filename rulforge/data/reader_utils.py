"""File, download and sliding-window utilities shared by dataset readers."""
import os
import tempfile

import numpy as np
import requests  # type: ignore
from tqdm import tqdm  # type: ignore

GDRIVE_URL_BASE = "https://docs.google.com/uc?export=download"


def get_files_in_path(path: str, condition = None):
    """List matching entries in a directory in alphabetical path order.

    Parameters
    ----------
    path : str
        Filesystem path for the operation.
    condition : callable or None
        Optional predicate applied to each directory entry name. Default is
        ``None``.

    Returns
    -------
    list of str
        Full paths of matching directory entries.
    """
    if condition is None:
        feature_files = [f for f in os.listdir(path)]
    else:
        feature_files = [f for f in os.listdir(path) if condition(f)]
    feature_files = sorted(os.path.join(path, f) for f in feature_files)

    return feature_files


def get_targets_from_file_paths(
    file_paths, timestep_from_file_path
) :
    """Build per-run RUL vectors from acquisition identifiers in file paths.

    Parameters
    ----------
    file_paths : mapping
        runs represented as dict of feature file paths.
    timestep_from_file_path : callable
        Function to convert a feature file path to a time step.

    Returns
    -------
    dict
        Run IDs mapped to floating RUL vectors, one RUL per file in the
        original order.

    Notes
    -----
    Subtract each acquisition time from the maximum time in its run and add
    one.
    """
    targets = {}
    for run_idx, run_files in file_paths.items():
        run_targets = np.empty(len(run_files))
        for i, file_path in enumerate(run_files):
            run_targets[i] = timestep_from_file_path(file_path)
        run_targets = np.max(run_targets) - run_targets + 1
        targets[run_idx] = run_targets

    return targets


def extract_windows(
    seq: np.ndarray,
    window_size: int,
    dilation: int = 1,
    mode = "memory",
) -> np.ndarray:
    """Extract unit-stride windows from a sensor sequence.

    Parameters
    ----------
    seq : np.ndarray
        sequence to extract windows from.
    window_size : int
        length of the sliding window.
    dilation : int
        dilation of the sliding window. Default is ``1``.
    mode : {'memory', 'memmap'}
        create windows either in memory or on disk. Default is ``'memory'``.

    Returns
    -------
    numpy.ndarray
        Windowed sequence of shape (time - (window_size - 1) * dilation,
        window_size, ...).

    Raises
    ------
    ValueError
        The requested mode is unknown or window_size * dilation exceeds
        the available number of time steps.
    """
    if (window_size * dilation) > len(seq):
        raise ValueError(
            f"Cannot extract windows of size {window_size} with dilation {dilation} "
            f"from a sequence of length {len(seq)}."
        )
    if mode == "memory":
        windows = _extract_windows_in_memory(seq, window_size, dilation)
    elif mode == "memmap":
        windows = _extract_windows_memmap(seq, window_size, dilation)
    else:
        raise ValueError(f"Unknown mode {mode}.")

    return windows


def _extract_windows_in_memory(seq, window_size, dilation):
    num_frames = seq.shape[0] - (window_size - 1) * dilation
    window_idx = np.arange(window_size)[None, :] * dilation
    window_idx = window_idx + np.arange(num_frames)[:, None]
    windows = seq[window_idx]

    return windows


def _extract_windows_memmap(seq, window_size, dilation):
    num_frames = seq.shape[0] - (window_size - 1) * dilation
    window_idx = np.arange(window_size)[None, :] * dilation
    with tempfile.NamedTemporaryFile() as tmp_file:
        windows = np.memmap(
            tmp_file.name,
            dtype=np.float32,
            mode="w+",
            shape=(num_frames, window_size, *seq.shape[1:]),
        )
    for i in range(num_frames):
        windows[i] = seq[window_idx + i]
    windows.flush()

    return windows


def strided_target_windows(features, targets, window_size, step):
    """Pair each strided raw window with the target at its final time step."""
    from numpy.lib.stride_tricks import sliding_window_view

    windows, aligned = [], []
    for run, labels in zip(features, targets):
        view = sliding_window_view(run, window_shape=window_size, axis=0)[::step]
        windows.append(view.transpose(0, 2, 1))
        endpoints = window_size - 1 + step * np.arange(len(view))
        aligned.append(np.asarray(labels)[endpoints])
    return windows, aligned


def adjust_run_targets(targets, max_rul, normalize, clip=None):
    """Apply the reader's cap or onset convention, then optional per-run normalization."""
    if max_rul is not None:
        targets = [np.minimum(target, max_rul) for target in targets]
    elif clip is not None:
        targets = clip(targets)
    if normalize:
        targets = [target / np.max(target) for target in targets]
    return targets


def filter_milling_measurements(frame, missing_fraction, sigma, interpolate=False):
    """Keep eligible columns and filter rows using each column's sigma cutoff."""
    excluded, columns = [], []
    for column in frame.columns:
        values = frame[column]
        if values.isna().sum() / frame.shape[0] < missing_fraction:
            columns.append(column)
        mean, width = values.mean(), sigma * values.std()
        excluded.extend(frame.index[(values > mean + width) | (values < mean - width)])

    filtered = frame.drop(excluded, axis=0)
    filtered.index = range(filtered.shape[0])
    filtered = filtered[columns]
    if interpolate:
        filtered = filtered.interpolate()
    return filtered.dropna()


def download_file(url: str, save_path: str) -> None:
    """Download an archive to the provided path.

    Parameters
    ----------
    url : str
        URL of the dataset archive to download.
    save_path : str
        Filesystem path for the operation.
    """
    response = requests.get(url, stream=True)
    if not response.status_code == 200:
        raise RuntimeError(f"Download failed. Server returned {response.status_code}")
    _write_content(response, save_path)


def download_gdrive_file(file_id: str, save_path: str) -> None:
    """Download a file by Google Drive identifier.

    Parameters
    ----------
    file_id : str
        Google Drive file identifier.
    save_path : str
        Filesystem path for the operation.
    """
    session = requests.Session()
    response = session.get(GDRIVE_URL_BASE, params={"id": file_id}, stream=True)
    if response.text.startswith("<!DOCTYPE html>"):
        params = {"id": file_id, "confirm": "t"}
        response = session.post(GDRIVE_URL_BASE, params=params, stream=True)
    if response.status_code == 429:
        raise RuntimeError(
            "Download failed. Server returned 429. "
            "This is usually caused by too many requests. "
            "Please try again later."
        )
    elif not response.status_code == 200:
        raise RuntimeError(f"Download failed. Server returned {response.status_code}")
    _write_content(response, save_path)


def _write_content(response: requests.Response, save_path: str) -> None:
    content_len = int(response.headers["Content-Length"])
    with open(save_path, mode="wb") as f:
        pbar = tqdm(unit="B", unit_scale=True, unit_divisor=1024, total=content_len)
        pbar.clear()
        for chunk in response.iter_content(chunk_size=32768):
            if chunk:
                pbar.update(len(chunk))
                f.write(chunk)
                f.flush()
        pbar.close()

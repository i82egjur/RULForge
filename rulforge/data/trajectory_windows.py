import tempfile
import numpy as np


class TrajectoryWindows:
    @staticmethod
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
            windows = TrajectoryWindows._extract_windows_in_memory(seq, window_size, dilation)
        elif mode == "memmap":
            windows = TrajectoryWindows._extract_windows_memmap(seq, window_size, dilation)
        else:
            raise ValueError(f"Unknown mode {mode}.")

        return windows

    @staticmethod
    def _extract_windows_in_memory(seq, window_size, dilation):
        num_frames = seq.shape[0] - (window_size - 1) * dilation
        window_idx = np.arange(window_size)[None, :] * dilation
        window_idx = window_idx + np.arange(num_frames)[:, None]
        windows = seq[window_idx]

        return windows

    @staticmethod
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

    @staticmethod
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


extract_windows = TrajectoryWindows.extract_windows
strided_target_windows = TrajectoryWindows.strided_target_windows

"""Supervised loaders shared by LSTM, attention and other point regressors."""
from torch.utils.data import DataLoader

from rulforge.data.partitions import complete_trajectories, training_label_scale
from rulforge.data.windows import WindowDataset, normalized_windows


class SupervisedSampling:
    @staticmethod
    def preprocess_lstm(x_train, y_train, x_val, y_val, x_test, y_test,
                        batch_size=128, seed=42,
                        exponential_smoothing=False, smoothing_span=40,
                        normalize_rul=True, step=1, evaluation_batch_size=None, complete_only=True):
        """Fit the RUL scale on complete training runs and construct three loaders.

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
            Positive number of examples per batch. Default is ``128``.
        seed : int or None
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``42``.
        exponential_smoothing : bool
            Apply exponential smoothing within each window before batching. Default
            is ``False``.
        smoothing_span : int
            Positive span for exponential input smoothing. Default is ``40``.
        normalize_rul : bool, optional
            Divide RULs by the maximum from complete training trajectories.
        step : int, optional
            Window stride within each training and validation trajectory.
        evaluation_batch_size : int or None, optional
            Maximum test batch size. None collects the entire test split at once.
        complete_only : bool, optional
            Require the training trajectories to end at failure. Set False for
            genuine observation-level training and validation splits.
        """
        if type(step) is not int or step < 1:
            raise ValueError("step must be a positive integer")
        if complete_only:
            x_train, y_train = complete_trajectories(x_train, y_train)
        max_rul = training_label_scale(y_train) if normalize_rul else 1.

        def dataset(features, labels):
            return WindowDataset(*normalized_windows(
                features, labels, max_rul, exponential_smoothing=exponential_smoothing,
                smoothing_span=smoothing_span))

        def subsample(features, labels):
            return dataset([run[::step] for run in features], [run[::step] for run in labels])

        train = subsample(x_train, y_train)
        val = subsample(x_val, y_val)
        # SensorPartitions allows one official terminal target for a test history.
        test_features = [run[-1:] if len(labels) == 1 else run
                         for run, labels in zip(x_test, y_test)]
        test = dataset(test_features, y_test)
        return (DataLoader(train, batch_size=batch_size, shuffle=True),
                DataLoader(val, batch_size=batch_size, shuffle=False),
                DataLoader(test, batch_size=evaluation_batch_size or len(test), shuffle=False), max_rul)

    @staticmethod
    def unlabelled_batches(runs, shape, *, batch_size, exponential_smoothing, smoothing_span):
        """Batch unlabelled windows with the same input preparation as RUL windows."""
        import numpy as np
        from rulforge.data.windows import smooth_windows

        arrays = [] if runs is None else [np.asarray(run, dtype=np.float32) for run in runs]
        if not arrays or not any(len(run) for run in arrays if run.ndim == 3):
            raise ValueError("window_reconstruction requires unlabelled SensorPartitions.pretraining windows")
        if any(run.ndim != 3 or run.shape[1:] != tuple(shape) for run in arrays):
            raise ValueError("window_reconstruction pretraining windows must match labelled (time, channels)")
        windows = (smooth_windows(arrays, smoothing_span) if exponential_smoothing
                   else np.concatenate(arrays))
        return DataLoader(WindowDataset(windows), batch_size=batch_size, shuffle=True)


preprocess_lstm = SupervisedSampling.preprocess_lstm
unlabelled_batches = SupervisedSampling.unlabelled_batches

"""Windowed data and health-indicator targets for matching trajectories."""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


class SimilaritySampling:
    @staticmethod
    def preprocess_windowed_similarity(train_x, train_y, val_x, val_y, test_x, test_y,
                                       batch_size=32,alpha=2.,
                                       shared_validation_runs=False):
        """Build masked health-indicator training sequences and test histories.

        Parameters
        ----------
        train_x : sequence of array-like
            Ordered trajectory arrays of shape (windows, time, channels).
        train_y : sequence of array-like
            Per-trajectory RUL vectors aligned to the sensor windows.
        val_x : sequence of array-like
            Ordered trajectory arrays of shape (windows, time, channels).
        val_y : sequence of array-like
            Per-trajectory RUL vectors aligned to the sensor windows.
        test_x : sequence of array-like
            Ordered trajectory arrays of shape (windows, time, channels).
        test_y : sequence of array-like
            Per-trajectory RUL vectors aligned to the sensor windows.
        batch_size : int
            Positive number of examples per batch. Default is ``32``.
        alpha : float
            Scalar coefficient used by the component. Default is ``2.0``.
        shared_validation_runs : bool
            Indicate that validation histories have known labels and can share
            training trajectory identities. Default is ``False``.
        """
        def loader(windows, targets, lengths, shuffle):
            observations = torch.as_tensor(np.concatenate(windows), dtype=torch.float32)
            health = np.concatenate([1 - ((length - y) / length) ** alpha
                                     for length, y in zip(lengths, targets)])
            health = torch.as_tensor(health, dtype=torch.float32)[:, None].expand(-1, observations.shape[1])
            mask = torch.ones_like(health, dtype=torch.uint8)
            return DataLoader(TensorDataset(observations, health, mask), batch_size=batch_size, shuffle=shuffle)

        if shared_validation_runs:
            # FEMTO validation withholds a segment of each independent learning run.
            if len(train_y) != len(val_y):
                raise ValueError("Shared validation requires one segment per learning run")
            train_lengths = val_lengths = [len(y) + len(v) for y, v in zip(train_y, val_y)]
        else:
            train_lengths = [max(len(y), float(np.max(y))) for y in train_y]
            val_lengths = [max(len(y), float(np.max(y))) for y in val_y]
        return (loader(train_x, train_y, train_lengths, True),
                loader(val_x, val_y, val_lengths, False), (train_x, test_x, test_y), 1.)


preprocess_windowed_similarity = SimilaritySampling.preprocess_windowed_similarity

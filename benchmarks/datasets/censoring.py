"""Censoring utilities for run-to-failure trajectories."""
import math

import numpy as np


class IncrementalCensoring:
    @staticmethod
    def apply_incremental_censoring(x_list, y_list, already_censored_indices, target_prop, *, rng=None):
        """Apply accumulating right censoring and optional left censoring to runs.

        Parameters
        ----------
        x_list : sequence of array-like
            Ordered trajectory arrays of shape (windows, time, channels).
        y_list : sequence of array-like
            Per-trajectory RUL vectors aligned to the sensor windows.
        already_censored_indices : dict of int to float
            Mapping updated in place with the retained fraction of each newly
            censored run.
        target_prop : float or None
            Fraction of eligible trajectories selected for censoring, normally in
            [0, 1].
        rng : object or None
            NumPy random generator. None uses the global NumPy generator.

        Returns
        -------
        tuple
            Truncated feature runs, aligned RUL runs, and the updated mapping of
            retained fractions.
        """
        rng = np.random if rng is None else rng
        target_prop = 0.0 if target_prop is None else target_prop
        if not 0 <= target_prop <= 1:
            raise ValueError("The censoring proportion must be between zero and one")
        eligible = len(x_list) - 1
        target_count = math.ceil(eligible * target_prop) if target_prop > 0 else 0
        retained = dict(already_censored_indices)
        needed = target_count - len(already_censored_indices)
        if needed > 0:
            available = [i for i in range(eligible) if i not in retained]
            sampled = rng.choice(available, needed, replace=False)
            additions = [(i, rng.uniform(0.5, 0.9)) for i in sampled]
            already_censored_indices.update(additions)
            retained.update(additions)

        x_final, y_final = [], []
        for i, (features, labels) in enumerate(zip(x_list, y_list)):
            features, labels = np.array(features), np.array(labels)
            if i in retained:
                end = max(1, int(len(labels) * retained[i]))
                features, labels = features[:end], labels[:end]
                if rng.random() > 0.5 and len(labels) > 10:
                    start = int(len(labels) * rng.uniform(0.1, 0.3))
                    features, labels = features[start:], labels[start:]
            x_final.append(features)
            y_final.append(labels)
        return x_final, y_final, already_censored_indices


apply_incremental_censoring = IncrementalCensoring.apply_incremental_censoring


def simulated_variational_censoring(partitions, method, proportion=0.99, seed=42):
    """Mark benchmark-selected complete trajectories as unlabelled."""
    from dataclasses import replace

    from rulforge.data.partitions import complete_trajectories

    if method not in ("rvae", "koopman_vae") or partitions.training_censored is not None:
        return partitions
    features, targets = complete_trajectories(*partitions.train)
    if not 0 <= proportion < 1:
        raise ValueError("Simulated censoring requires a proportion in [0, 1)")
    selected = np.random.RandomState(seed).choice(len(features), int(len(features) * proportion), replace=False)
    masks = [np.full(len(run), index in selected, dtype=np.bool_) for index, run in enumerate(features)]
    return replace(partitions, train=(features, targets), training_censored=masks)

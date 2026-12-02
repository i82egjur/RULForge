"""File, download and sliding-window utilities shared by dataset readers."""

import os
import numpy as np


class RunFiles:
    @staticmethod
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

    @staticmethod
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


get_files_in_path = RunFiles.get_files_in_path
get_targets_from_file_paths = RunFiles.get_targets_from_file_paths

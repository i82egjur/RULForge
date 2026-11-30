"""Resolve the locally configured reader data directory."""

import os


class DatasetDirectory:
    @staticmethod
    def get_data_root() -> str:
        """Resolve the local dataset root directory.

        Returns
        -------
        str
            Dataset directory path.
        """
        configured = os.environ.get("RUL_DATASETS_DATA_ROOT")
        if configured is not None:
            if not os.path.isdir(configured):
                raise ValueError("RUL_DATASETS_DATA_ROOT must name an existing directory: " + configured)
            return configured
        root = os.path.expanduser("~/dataset")
        os.makedirs(root, exist_ok=True)
        return root


get_data_root = DatasetDirectory.get_data_root

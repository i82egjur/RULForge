import numpy as np


class ReaderTargets:
    @staticmethod
    def adjust_run_targets(targets, max_rul, normalize, clip=None):
        """Apply the reader's cap or onset convention, then optional per-run normalization."""
        if max_rul is not None:
            targets = [np.minimum(target, max_rul) for target in targets]
        elif clip is not None:
            targets = clip(targets)
        if normalize:
            targets = [target / np.max(target) for target in targets]
        return targets


adjust_run_targets = ReaderTargets.adjust_run_targets

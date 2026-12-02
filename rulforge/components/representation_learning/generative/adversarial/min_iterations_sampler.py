import numpy as np
from torch.utils.data import Sampler


class MinIterationsSampler(Sampler):
    """Sampler for min iterations batches.

    Parameters
    ----------
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.
    batch_size : int
        Positive number of examples per batch.
    min_batches : int
        Minimum number of batches targeted by replacement sampling. Default is
        ``30``.
    """
    def __init__(self, dataset, batch_size, min_batches=30):
        """See the class documentation for initialization parameters."""
        self.n = len(dataset)
        self.num_samples = max(self.n, min_batches * batch_size)

    def __iter__(self):
        """Iterate over the configured batches or observations."""
        indices = []

        while len(indices) < self.num_samples:
            indices.extend(np.random.permutation(self.n).tolist())

        return iter(indices[:self.num_samples])

    def __len__(self):
        """Return the number of items.

        Returns
        -------
        int
            Number of items.
        """
        return self.num_samples

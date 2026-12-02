"""Reduction of per-batch validation objectives."""

from rulforge.core.device import move_batch


def batch_mean(loader, objective, device, scale=1., weighted=False):
    """Return a validation callback for a batch or observation-weighted mean."""
    def score(model):
        total, count = 0., 0
        for batch in loader:
            weight = batch[0].size(0) if weighted else 1
            total += objective(model, move_batch(batch, device)).item() * weight
            count += weight
        if not count:
            raise ValueError("Validation loader has no usable batches")
        return total / count * scale
    return score

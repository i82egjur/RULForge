"""Parallel branches shared by the temporal Inception variants."""
import torch


def concatenate_branches(x, branches, *, pool=None, pool_input=None):
    """Join branch outputs along the channel axis, with an optional raw-input path."""
    outputs = [branch(x) for branch in branches]
    if pool is not None:
        outputs.append(pool(pool_input))
    return torch.cat(outputs, dim=1)

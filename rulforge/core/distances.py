"""Euclidean distances over the final feature axis."""

import numpy as np
import torch


def squared_difference(prediction, target=None):
    """Return elementwise squared residuals with ordinary broadcasting."""
    residual = prediction if target is None else prediction - target
    return residual ** 2


def absolute_difference(prediction, target=None):
    """Return elementwise absolute residuals with ordinary broadcasting."""
    residual = prediction if target is None else prediction - target
    return abs(residual)


def euclidean_distance(left, right, *, squared=False):
    """Compare broadcast-compatible feature vectors using their native backend."""
    if squared:
        return squared_difference(left, right).sum(-1)
    residual = left - right
    return (torch.norm(residual, dim=-1) if isinstance(residual, torch.Tensor)
            else np.linalg.norm(residual, axis=-1))

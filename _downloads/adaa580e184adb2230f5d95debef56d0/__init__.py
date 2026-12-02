"""Shared operations on diagonal Gaussian parameters."""

from torch.nn import functional as F


def softplus_scale(raw, minimum):
    """Map an unconstrained prediction to a standard deviation with an additive floor."""
    return F.softplus(raw) + minimum


def projected_diagonal_variance(scale, weights):
    """Project independent Gaussian coordinates onto one weighted scalar."""
    return (scale ** 2 * weights ** 2).sum(dim=-1)


__all__ = ["projected_diagonal_variance", "softplus_scale"]

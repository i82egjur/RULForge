"""Squared residual scores for point, reconstruction and sampled forecasts."""
import numpy as np
import torch
from torch.nn import functional as F

from rulforge.core.distances import squared_difference

from rulforge.components.generic.losses.base import BaseLoss


def root_mean_square(residual, dim=None, epsilon=0.0):
    """Reduce squared residuals before taking the root, optionally along an axis."""
    mean = mean_squared_residual(residual, dim)
    return square_root(mean, epsilon)


def square_root(value, epsilon=0.0):
    """Take the root after optionally adding a stabilizer."""
    value = value + epsilon if epsilon else value
    return value.sqrt() if isinstance(value, torch.Tensor) else np.sqrt(value)


def mean_squared_residual(residual, dim=None):
    """Average squared residuals in their original backend."""
    values = squared_difference(residual)
    return values.mean() if dim is None else values.mean(dim)


def check_draws(samples, target):
    """Validate aligned forecast samples (draws, batch) and a target vector."""
    if (samples.dim() != 2 or target.dim() != 1 or samples.size(1) != target.numel()
            or not samples.numel()):
        raise ValueError("Expected nonempty [draws, batch] samples and [batch] targets")


class SquaredErrorLoss(BaseLoss):
    r"""Score aligned point tensors or draws with squared error.

    The default computes :math:`\operatorname{mean}((p-y)^2)`. Set ``root=True``
    for :math:`\sqrt{\operatorname{mean}((p-y)^2)+\epsilon}`.
    ``norm=True`` uses the L2 norm divided by the square root of the element
    count and has a zero subgradient at exact agreement. ``sampled=True``
    computes one rooted score per draw, then averages over draws.
    The optional mean, sum or none reduction applies to ordinary squared error.

    Parameters
    ----------
    reduction : {'mean', 'sum', 'none'}, optional
        Reduce over all residual elements or return their squares. Rooted
        variants require mean reduction.
    root, norm, sampled : bool, optional
        Choose at most one rooted formulation. With all disabled, use
        ordinary squared error.
    epsilon : float, optional
        Add to the mean inside the square root for root and sampled modes.
    """
    def __init__(self, *, reduction="mean",
                 root=False, norm=False, sampled=False, epsilon=0.0):
        super().__init__()
        if sum((root, norm, sampled)) > 1 or (any((root, norm, sampled)) and reduction != "mean"):
            raise ValueError("Select one rooted formulation with mean reduction")
        self.reduction = reduction
        self.root = root
        self.norm = norm
        self.sampled = sampled
        self.epsilon = epsilon

    def forward(self, prediction, target):
        """Score matched tensors or aligned predictive draws.

        Parameters
        ----------
        prediction : torch.Tensor
            Same shape as target, or (draws, batch) in sampled mode.
        target : torch.Tensor
            Point target tensor. Sampled mode flattens it to (batch,).

        Returns
        -------
        torch.Tensor
            Scalar unless ordinary squared error uses reduction='none', in
            which case the shape is the same as target.
        """
        if self.sampled:
            target = target.reshape(-1)
            check_draws(prediction, target)
            return root_mean_square(prediction - target.view(1, -1), 1, self.epsilon).mean()
        self.matching(prediction, target)
        if self.norm:
            return torch.norm(prediction - target) / (target.numel() ** 0.5)
        if prediction.dtype != target.dtype or prediction.dtype not in (torch.float32, torch.float64):
            # Keep PyTorch's mixed-precision casting and native dtype contracts.
            value = F.mse_loss(prediction, target, reduction=self.reduction)
        elif self.reduction == "mean":
            value = mean_squared_residual(prediction - target)
        else:
            value = self.reduce(squared_difference(prediction, target), self.reduction)
        return square_root(value, self.epsilon) if self.root else value

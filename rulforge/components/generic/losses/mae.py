import torch
from torch import nn
from torch.nn import functional as F

from rulforge.core.distances import absolute_difference
from rulforge.components.generic.losses.base import BaseLoss


class MAELoss(nn.L1Loss, BaseLoss):
    """Mean absolute error with explicit shape validation.

    Parameters
    ----------
    reduction : {'mean', 'sum', 'none'}, default='mean'
        Reduce absolute errors by their mean or sum, or keep all elements.
    """
    def __init__(self, *, reduction="mean"):
        super().__init__(reduction=reduction)

    def forward(self, prediction, target):
        r"""Calculate absolute error after validating shapes.

        Parameters
        ----------
        prediction : torch.Tensor
            Floating forecasts with the same shape and units as target.
        target : torch.Tensor
            Floating targets with one value per forecast.

        Returns
        -------
        torch.Tensor
            Reduced scalar or elementwise errors of the same shape as target under
            reduction=none.

        Notes
        -----
        .. math::

            L=E[|\hat y-y|].
        """
        BaseLoss.matching(prediction, target)
        return absolute_loss(prediction, target, self.reduction)


def absolute_loss(prediction, target, reduction):
    """Reduce absolute residuals for already validated point tensors."""
    if prediction.dtype != target.dtype or prediction.dtype not in (torch.float32, torch.float64):
        return F.l1_loss(prediction, target, reduction=reduction)
    return BaseLoss.reduce(absolute_difference(prediction, target), reduction)

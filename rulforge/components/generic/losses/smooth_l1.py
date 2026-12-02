import torch
from torch.nn import functional as F
from rulforge.core.distances import absolute_difference, squared_difference

from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.mae import absolute_loss


class SmoothL1Loss(BaseLoss):
    """The enhanced trainer's beta-scaled Huber objective.

    Parameters
    ----------
    beta : float
        Positive transition width of the Smooth L1 quadratic region, or zero
        for absolute error. Default is ``1.0``.
    reduction : {'mean', 'sum', 'none'}
        Reduce over all elements or keep the elementwise result. Default is
        ``'mean'``.
    """
    def __init__(self, beta=1.0, reduction="mean"):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(self, prediction, target):
        r"""Apply the beta-scaled Huber error elementwise before reduction.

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
        Beta zero reduces to absolute error.

        .. math::

            \ell(e)=\begin{cases}e^2/(2\beta)& |e|<\beta,\\ |e|-\beta/2 & |e|\ge\beta.\end{cases}
        """
        BaseLoss.matching(prediction, target)
        if self.beta == 1:
            return F.smooth_l1_loss(prediction, target, reduction=self.reduction)
        if self.beta == 0:
            return absolute_loss(prediction, target, self.reduction)
        error = absolute_difference(prediction, target)
        return self.reduce(torch.where(error < self.beta, 0.5 * squared_difference(error) / self.beta,
                                  error - 0.5 * self.beta), self.reduction)

"""Point regression and reconstruction criteria."""
import torch
from torch import nn
from torch.nn import functional as F


def reduce(values, reduction):
    """Apply an elementwise loss reduction.

    Parameters
    ----------
    values : torch.Tensor
        Floating key, query and value vectors on the respective attention axes.
    reduction : {'mean', 'sum', 'none'}
        Reduce over all elements or keep the elementwise result.

    Returns
    -------
    torch.Tensor
        Reduced scalar or the input values when no reduction is requested.
    """
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError("Unsupported reduction: {}".format(reduction))


def matching(*values):
    """Validate that tensors are nonempty and have the same shape.

    Parameters
    ----------
    *values : torch.Tensor
        Floating key, query and value vectors on the respective attention axes.

    Raises
    ------
    ValueError
        Tensors are empty or their shapes differ.
    """
    if not values[0].numel() or any(x.shape != values[0].shape for x in values[1:]):
        raise ValueError("Expected nonempty tensors with matching shapes")


class MSELoss(nn.MSELoss):
    """Mean squared error with explicit shape validation.

    Parameters
    ----------
    size_average : bool or None, default=None
        Legacy averaging switch. A supplied value can override reduction.
    reduce : bool or None, default=None
        Legacy switch for reducing the elementwise loss. A supplied value
        can override reduction.
    reduction : {'mean', 'sum', 'none'}, default='mean'
        Reduce squared errors by their mean or sum, or keep all elements.
    """
    def forward(self, prediction, target):
        r"""Calculate squared error after validating shapes.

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

            L=E[(\hat y-y)^2].
        """
        matching(prediction, target)
        return super().forward(prediction, target)


class MAELoss(nn.L1Loss):
    """Mean absolute error with explicit shape validation.

    Parameters
    ----------
    size_average : bool or None, default=None
        Legacy averaging switch. A supplied value can override reduction.
    reduce : bool or None, default=None
        Legacy switch for reducing the elementwise loss. A supplied value
        can override reduction.
    reduction : {'mean', 'sum', 'none'}, default='mean'
        Reduce absolute errors by their mean or sum, or keep all elements.
    """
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
        matching(prediction, target)
        return super().forward(prediction, target)


class RMSELoss(nn.Module):
    """Root mean squared error with optional stabilization.

    Parameters
    ----------
    epsilon : float
        Numerical stabilization constant as used by this operation. Default is
        ``0.0``.
    """
    def __init__(self, epsilon=0.0):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.epsilon = epsilon
        self.mse = MSELoss()

    def forward(self, prediction, target):
        r"""Take the square root of mean squared error with an optional stabilizer.

        Parameters
        ----------
        prediction : torch.Tensor
            Floating forecasts with the same shape and units as target.
        target : torch.Tensor
            Floating targets with one value per forecast.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\sqrt{E[(\hat y-y)^2]+\epsilon}.
        """
        return (self.mse(prediction, target) + self.epsilon).sqrt()


class SmoothL1Loss(nn.Module):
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
        matching(prediction, target)
        if self.beta == 1:
            return F.smooth_l1_loss(prediction, target, reduction=self.reduction)
        if self.beta == 0:
            return F.l1_loss(prediction, target, reduction=self.reduction)
        error = (prediction - target).abs()
        return reduce(torch.where(error < self.beta, 0.5 * error.pow(2) / self.beta,
                                  error - 0.5 * self.beta), self.reduction)


class NormRMSELoss(nn.Module):
    """RMSE via the L2 norm, preserving its zero-residual subgradient."""
    def forward(self, prediction, target):
        r"""Calculate RMSE from the L2 norm of the residual tensor.

        Parameters
        ----------
        prediction : torch.Tensor
            Floating forecasts with the same shape and units as target.
        target : torch.Tensor
            Floating targets with one value per forecast.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\|\hat y-y\|_2/\sqrt{n}.
        """
        matching(prediction, target)
        return torch.norm(prediction - target) / (target.numel() ** 0.5)

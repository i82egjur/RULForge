"""Contract shared by native PyTorch loss modules."""
from abc import ABC, abstractmethod

from torch import nn


class BaseLoss(nn.Module, ABC):
    """Evaluate an objective on the inputs required by its loss group.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    @abstractmethod
    def forward(self, *inputs):
        """Return the loss tensor.

        Parameters
        ----------
        inputs : tuple
            Inputs required by the concrete implementation in its declared layout.

        Returns
        -------
        torch.Tensor
            Objective values or a reduced scalar, according to the loss implementation.
        """

    @staticmethod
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

        Returns
        -------
        None
            Successful shape validation leaves the inputs unchanged.
        """
        if not values[0].numel() or any(x.shape != values[0].shape for x in values[1:]):
            raise ValueError("Expected nonempty tensors with matching shapes")

    @staticmethod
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

import torch
from torch import nn
from rulforge.components.generic.regressors.base import BaseRegressor


class SigmoidColumnHead(nn.Linear, BaseRegressor):
    """Apply a sigmoid to a scalar affine readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """

    input_kind = 'vector'
    prediction_kind = 'point_column'
    def __init__(self, input_dim):
        """See the class documentation for initialization parameters."""
        super().__init__(input_dim, 1)

    def forward(self, x):
        """Bound the linear point estimate to the normalized RUL scale.

        Parameters
        ----------
        x : torch.Tensor
            Floating features of shape (batch, input_dim).

        Returns
        -------
        torch.Tensor
            Point prediction of shape (batch, 1) after a sigmoid.
        """
        return torch.sigmoid(super().forward(x))

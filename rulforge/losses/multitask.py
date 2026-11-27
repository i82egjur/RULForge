"""Joint RUL regression and near-term failure classification objectives."""
import math

import torch
from torch import nn

from .regression import MSELoss, matching


class RULFailureLoss(nn.Module):
    """Add RUL MSE and mean class-weighted binary cross-entropy.

    Parameters
    ----------
    negative_weight : float, optional
        Multiplier on each negative event example. Default is 1.
    positive_weight : float, optional
        Multiplier on each positive event example. Default is 2.
    epsilon : float, optional
        Keras backend probability clipping and logarithm constant.

    Notes
    -----
    The binary term reduces by the number of examples. Each binary example
    multiplies its own cross-entropy before this reduction. Both tasks then
    enter the joint loss with coefficient one.
    """

    def __init__(self, negative_weight=1., positive_weight=2., epsilon=1e-7):
        super().__init__()
        if any(not math.isfinite(w) or w < 0 for w in (negative_weight, positive_weight)):
            raise ValueError("Binary class weights must be finite and nonnegative")
        if not 0 < epsilon < 0.5:
            raise ValueError("epsilon must lie strictly between zero and 0.5")
        self.mse = MSELoss()
        self.negative_weight = negative_weight
        self.positive_weight = positive_weight
        self.epsilon = epsilon

    def forward(self, prediction, target):
        """Compute the joint loss from aligned (RUL, event) columns.

        Parameters
        ----------
        prediction : torch.Tensor
            Matrix (batch, 2) with RUL and sigmoid event probability.
        target : torch.Tensor
            Matrix (batch, 2) with RUL and a binary event indicator.

        Returns
        -------
        torch.Tensor
            Scalar loss in model objective units.
        """
        matching(prediction, target)
        if target.dim() != 2 or target.size(1) != 2:
            raise ValueError("RULFailureLoss requires (RUL, event) columns")
        event = target[:, 1]
        eps = self.epsilon
        p = prediction[:, 1].clamp(min=eps, max=1. - eps)
        weights = torch.where(event == 1., torch.full_like(event, self.positive_weight),
                              torch.full_like(event, self.negative_weight))
        binary = -(event * (p + eps).log() + (1. - event) * (1. - p + eps).log())
        return self.mse(prediction[:, 0], target[:, 0]) + (binary * weights).mean()

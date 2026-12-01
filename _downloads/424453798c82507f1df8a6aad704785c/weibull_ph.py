"""Parametric proportional hazards with a shared Weibull baseline."""
import torch
from torch import nn

from rulforge.components.survival.heads.survival_head import SurvivalHead


class WeibullPHHead(SurvivalHead):
    """Return log risk followed by shared baseline log scale and raw shape.

    Parameters
    ----------
    input_dim : int
        Width of the vector representation.
    """

    def __init__(self, input_dim):
        super().__init__(input_dim, 1)
        self.linear = nn.Linear(input_dim, 1, bias=False)
        self.baseline = nn.Parameter(torch.zeros(2))

    def forward(self, features):
        """Transform the encoded representation.

        Parameters
        ----------
        features : torch.Tensor
            Vector representation of shape (batch, input_dim).

        Returns
        -------
        torch.Tensor
            Three columns containing log relative risk, shared log scale and shared raw shape.
        """
        risk = super().forward(features)
        return torch.cat((risk, self.baseline.expand(len(risk), 2)), dim=1)

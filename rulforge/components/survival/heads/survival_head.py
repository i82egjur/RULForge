"""Readout from a vector representation to raw survival outputs."""
from torch import nn

from rulforge.components.generic.regressors.base import BaseRegressor


class SurvivalHead(BaseRegressor):
    """Affine head with a formulation-specific output width.

    The outputs are unconstrained scores. The loss and inference use the same
    transformations to map them to event-time parameters.

    Parameters
    ----------
    input_dim : int
        Width of the encoder readout.
    output_dim : int
        Number of raw scores required by the likelihood.
    """
    input_kind = "vector"
    prediction_kind = "survival_parameters"

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_size = input_dim
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, features):
        """Transform the encoded representation.

        Parameters
        ----------
        features : torch.Tensor
            One vector per observation, shaped (batch, input_dim).

        Returns
        -------
        torch.Tensor
            Unconstrained formulation outputs of shape (batch, output_dim).
        """
        if features.dim() != 2 or features.size(1) != self.input_size:
            raise ValueError("SurvivalHead requires one feature vector per window")
        return self.linear(features)

"""Map a declared input representation to the declared prediction."""
from abc import ABC, abstractmethod

from torch import nn


class BaseRegressor(nn.Module, ABC):
    """Map a declared input representation to the declared prediction."""

    input_kind: str
    prediction_kind: str

    @abstractmethod
    def forward(self, *inputs):
        """Apply the regressor to its declared inputs."""

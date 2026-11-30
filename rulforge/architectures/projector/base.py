"""Contract for native representation transformations."""
from abc import ABC, abstractmethod

from torch import nn


class BaseProjector(nn.Module, ABC):
    """Transform one representation and optionally declare its geometry.

    A representation may be a tensor or a structured value. A stage can
    declare input_kind, input_size, output_kind and output_size for pipeline
    validation. External stages can expose the same metadata independently.
    """

    @abstractmethod
    def forward(self, encoded):
        """Return the transformed representation."""

    @staticmethod
    def temporal_sequence(encoded):
        """Return values from a tensor or an unpacked PyTorch recurrent result."""
        return encoded[0] if isinstance(encoded, tuple) else encoded

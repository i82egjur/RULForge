"""Decode a declared representation into the declared output."""
from abc import ABC, abstractmethod

from torch import nn


class BaseDecoder(nn.Module, ABC):
    """Decode a declared representation into the declared output."""

    input_kind: str
    output_kind: str

    @abstractmethod
    def forward(self, *inputs):
        """Apply the decoder to its declared inputs."""

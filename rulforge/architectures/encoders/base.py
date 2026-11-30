"""Encode model inputs into the declared representation."""

from abc import ABC, abstractmethod

from torch import nn


class BaseEncoder(nn.Module, ABC):
    """Encode model inputs into the declared representation."""

    # The layout of the external input, before any internal operations.
    input_layout = "time_major"
    output_kind: str

    @abstractmethod
    def forward(self, *inputs):
        """Apply the encoder to its declared inputs."""

from .components.feature_sequential import FeatureSequential

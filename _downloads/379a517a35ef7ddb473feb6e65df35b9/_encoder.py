"""Encode model inputs into the declared representation."""

from abc import ABC, abstractmethod

from torch import nn


class BaseEncoder(nn.Module, ABC):
    """Encode sensor windows shaped (batch, time, channels).

    Implementations declare output_kind and output_size, the representation
    semantics and per-observation feature width. A separate encode_features
    boundary may declare feature_kind and feature_size for projector pipelines.
    """

    # The layout of the external input, before any internal operations.
    input_layout = "time_major"
    output_kind: str
    output_size: int

    @abstractmethod
    def forward(self, *inputs):
        """Apply the encoder to its declared inputs."""

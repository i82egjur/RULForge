"""Representation transformations between encoders and their consumers."""

from torch import nn
from .flatten import Flatten
from .latent_projection import LatentProjection
from .attention import SelfAttentionPooling
from .base import BaseProjector
from .dense_layer import DenseProjection
from .gaussian import GaussianProjection
from .projection_head import ProjectionHead
from .sequence import SequenceProjection
from .pipeline import ProjectorPipeline
from .last_state import LastState
from .last_step import LastStep
from .masked_lstm_output import MaskedLSTMOutput
from .temporal_average import TemporalAverage


Linear = nn.Linear
__all__ = [
    "BaseProjector", "LastStep", "LastState", "MaskedLSTMOutput", "TemporalAverage", "SelfAttentionPooling",
    "Flatten", "Linear", "DenseProjection", "ProjectionHead", "SequenceProjection",
    "GaussianProjection", "LatentProjection", "Identity", "ProjectorPipeline",
]

from .identity import Identity

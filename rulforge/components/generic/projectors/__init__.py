"""Representation transformations between encoders and their consumers."""

from torch import nn
from rulforge.components.generic.projectors.flatten import Flatten
from rulforge.components.generic.projectors.latent_projection import LatentProjection
from rulforge.components.generic.projectors.attention import SelfAttentionPooling
from rulforge.components.generic.projectors.base import BaseProjector
from rulforge.components.generic.projectors.dense_layer import DenseProjection
from rulforge.components.generic.projectors.gaussian import GaussianProjection
from rulforge.components.generic.projectors.projection_head import ProjectionHead
from rulforge.components.generic.projectors.sequence import SequenceProjection
from rulforge.components.generic.projectors.pipeline import ProjectorPipeline
from rulforge.components.generic.projectors.last_state import LastState
from rulforge.components.generic.projectors.last_step import LastStep
from rulforge.components.generic.projectors.masked_lstm_output import MaskedLSTMOutput
from rulforge.components.generic.projectors.temporal_average import TemporalAverage


Linear = nn.Linear
__all__ = [
    "BaseProjector", "LastStep", "LastState", "MaskedLSTMOutput", "TemporalAverage", "SelfAttentionPooling",
    "Flatten", "Linear", "DenseProjection", "ProjectionHead", "SequenceProjection",
    "GaussianProjection", "LatentProjection", "Identity", "ProjectorPipeline",
]

from rulforge.components.generic.projectors.identity import Identity

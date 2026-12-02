"""Public projectors for composing RULForge models."""

from ..generic.projectors.attention import SelfAttentionPooling
from ..generic.projectors.dense_layer import DenseProjection
from ..generic.projectors.flatten import Flatten
from ..generic.projectors.gaussian import GaussianProjection
from ..generic.projectors.identity import Identity
from ..generic.projectors.last_state import LastState
from ..generic.projectors.last_step import LastStep
from ..generic.projectors.latent_projection import LatentProjection
from ..generic.projectors.pipeline import ProjectorPipeline
from ..generic.projectors.projection_head import ProjectionHead
from ..generic.projectors.sequence import SequenceProjection
from ..generic.projectors.temporal_average import TemporalAverage
from torch.nn import Linear

__all__ = [
    "DenseProjection",
    "Flatten",
    "GaussianProjection",
    "Identity",
    "LastState",
    "LastStep",
    "LatentProjection",
    "Linear",
    "ProjectionHead",
    "ProjectorPipeline",
    "SelfAttentionPooling",
    "SequenceProjection",
    "TemporalAverage",
]

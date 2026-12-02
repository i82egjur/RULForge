"""Public components for composing RUL estimation methods."""

from .direct_regression.masked_gaussian import MaskedVariationalLSTM
from .direct_regression.positive_gaussian import PositiveGaussianHead
from .direct_regression.variational.inception_conv2d import DeVolInceptionEncoder
from .direct_regression.variational.recurrent.bayesian_lstm import FlipoutLSTMEncoder
from .generic.decoders.convolutional import TemporalConvDecoder
from .generic.decoders.dense.sequence_mlp import MLPDecoder
from .generic.decoders.recurrent.attention import AttentionDecoder
from .generic.encoded_regressor import EncodedRegressor
from .generic.encoders.convolutional import TemporalConvEncoder
from .generic.encoders.convolutional.pooled_conv import PooledConv
from .generic.encoders.hybrid.qdr.qdr import CompactTemporalEncoder
from .generic.encoders.probabilistic.gaussian_recurrent import ProbabilisticLSTM
from .generic.encoders.recurrent import GRUEncoder, LSTMEncoder, StackedLSTM
from .generic.layers.distributions import GaussianNet
from .generic.projectors import (
    DenseProjection, Flatten, GaussianProjection, Identity, LastState, LastStep,
    ProjectorPipeline, SelfAttentionPooling, TemporalAverage,
)
from .generic.regressors.deterministic.mlp.mlp import MLPHead
from .representation_learning.generative.dense_gaussian import DenseVariationalEncoder
from .similarity.autoencoders import LSTMAutoencoder, SMSAE
from .similarity.autoencoders.encoder import SimilarityEncoder

__all__ = [
    "AttentionDecoder", "CompactTemporalEncoder", "DeVolInceptionEncoder", "DenseProjection", "DenseVariationalEncoder",
    "EncodedRegressor", "Flatten", "FlipoutLSTMEncoder", "GRUEncoder", "GaussianNet",
    "GaussianProjection", "Identity", "LSTMAutoencoder", "LSTMEncoder", "LastState",
    "LastStep", "MLPDecoder", "MLPHead", "MaskedVariationalLSTM", "PooledConv",
    "PositiveGaussianHead", "ProbabilisticLSTM", "ProjectorPipeline", "SMSAE",
    "SelfAttentionPooling", "SimilarityEncoder", "StackedLSTM", "TemporalAverage",
    "TemporalConvDecoder", "TemporalConvEncoder",
]

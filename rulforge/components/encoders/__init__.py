"""Public encoders for composing RULForge models."""

from ..direct_regression.masked_gaussian import MaskedVariationalLSTM
from ..direct_regression.variational.inception_conv2d.inception_conv2d import DeVolInceptionEncoder
from ..direct_regression.variational.recurrent.bayesian_lstm import FlipoutLSTMEncoder
from ..generic.encoders.attention.transformer.gated import GatedTransformerEncoder
from ..generic.encoders.convolutional.cnn import TemporalConvEncoder
from ..generic.encoders.convolutional.pooled_conv import PooledConv
from ..generic.encoders.hybrid.qdr.qdr import CompactTemporalEncoder
from ..generic.encoders.probabilistic.gaussian_recurrent import ProbabilisticLSTM
from ..generic.encoders.recurrent.gru_layer import GRUEncoder
from ..generic.encoders.recurrent.lstm import LSTMEncoder
from ..generic.encoders.recurrent.stacked_lstm import StackedLSTM
from ..representation_learning.generative.attention_gru import SAMBiGRU
from ..representation_learning.generative.dense_gaussian import DenseVariationalEncoder
from ..representation_learning.generative.energy_based.rbm import ConvolutionalRBM
from ..similarity.autoencoders.encoder import SimilarityEncoder

__all__ = [
    "CompactTemporalEncoder",
    "ConvolutionalRBM",
    "DeVolInceptionEncoder",
    "DenseVariationalEncoder",
    "FlipoutLSTMEncoder",
    "GRUEncoder",
    "GatedTransformerEncoder",
    "LSTMEncoder",
    "MaskedVariationalLSTM",
    "PooledConv",
    "ProbabilisticLSTM",
    "SAMBiGRU",
    "SimilarityEncoder",
    "StackedLSTM",
    "TemporalConvEncoder",
]

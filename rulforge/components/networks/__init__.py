"""Public networks for composing RULForge models."""

from ..direct_regression.architectures.convolutional.cnn import CNN
from ..direct_regression.architectures.convolutional.inception_time import InceptionTime
from ..direct_regression.architectures.convolutional.mvcnn import MVCNN
from ..direct_regression.architectures.graph.astgcnn import ASTGCNN
from ..direct_regression.architectures.graph.dvgtformer import DVGTformer
from ..direct_regression.architectures.graph.fcstgnn import FCSTGNN
from ..direct_regression.architectures.graph.grucm import GRUCM
from ..direct_regression.architectures.graph.hagcn import HAGCN
from ..direct_regression.architectures.graph.hier_corr_pool import HierCorrPool
from ..direct_regression.architectures.graph.logo import LOGO
from ..direct_regression.architectures.graph.rgcnu import RGCNU
from ..direct_regression.architectures.graph.st_conv import STConv
from ..direct_regression.architectures.graph.stagnn import STAGNN
from ..direct_regression.architectures.graph.stfa import STFA
from ..direct_regression.architectures.graph.stgnn import STGNN
from ..direct_regression.architectures.recurrent.attention_lstm import AttentionLSTM
from ..direct_regression.architectures.recurrent.cnlstm import CNLSTM
from ..direct_regression.architectures.recurrent.lstm import LSTM
from ..direct_regression.architectures.transformer.gcu_transformer import GCUTransformer
from ..direct_regression.variational.gaussian_rul import GaussianRUL
from ..generic.encoded_regressor import EncodedRegressor
from ..pseudo_label.distillation_network import DistillationRegressor
from ..representation_learning.generative.adversarial.discriminator import RULDiscriminator
from ..representation_learning.generative.conditional_generator import ConditionalGenerator
from ..representation_learning.reconstruction.cnn_autoencoder import AutoencoderPretraining
from ..similarity.autoencoders.attention import SMSAE
from ..similarity.autoencoders.lstm import LSTMAutoencoder

__all__ = [
    "ASTGCNN",
    "AttentionLSTM",
    "AutoencoderPretraining",
    "CNLSTM",
    "CNN",
    "ConditionalGenerator",
    "DVGTformer",
    "DistillationRegressor",
    "EncodedRegressor",
    "FCSTGNN",
    "GCUTransformer",
    "GRUCM",
    "GaussianRUL",
    "HAGCN",
    "HierCorrPool",
    "InceptionTime",
    "LOGO",
    "LSTM",
    "LSTMAutoencoder",
    "MVCNN",
    "RGCNU",
    "RULDiscriminator",
    "SMSAE",
    "STAGNN",
    "STConv",
    "STFA",
    "STGNN",
]

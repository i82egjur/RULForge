"""Public RUL methods with a shared fit and predict interface."""
from .adversarial import SRGAN
from .bayesian import BayesianLSTM, BayesRUL
from .catalog import available_models, model_catalog
from .contrastive import CBHRL, SSL, USL, Siamese
from .direct_regression import (
    ASTGCNN,
    CNN,
    DVGTformer,
    FCSTGNN,
    GCUTransformer,
    GRUCM,
    HAGCN,
    LOGO,
    LSTM,
    MVCNN,
    RGCNU,
    STAGNN,
    STConv,
    STFA,
    STGNN,
    AttentionLSTM,
    HierCorrPool,
)
from .direct_regression.cnlstm import CNLSTM
from .direct_regression.inception import InceptionTime
from .distillation import StatisticalPseudoLabels
from .energy_based import RBM
from .health_indicator import Similarity
from .reconstruction import CNNAutoencoder
from .survival import CoxPH, DeepHit, DiscreteWeibullRUL, WeibullRUL
from .temporal import KIDM, KoopmanVAE
from .variational import CVAE, RVAE, RVE, SAMSVAE

__all__ = [
    "available_models", "model_catalog",
    "ASTGCNN", "AttentionLSTM", "BayesRUL", "BayesianLSTM", "CBHRL", "CNN",
    "CNNAutoencoder", "CNLSTM", "CVAE", "DVGTformer", "FCSTGNN", "GCUTransformer",
    "GRUCM", "HAGCN", "HierCorrPool", "InceptionTime", "KIDM", "KoopmanVAE",
    "LOGO", "LSTM", "MVCNN",
    "RBM", "RGCNU", "RVAE", "RVE", "SAMSVAE", "SRGAN", "SSL", "STAGNN",
    "STConv", "STFA", "STGNN", "Siamese", "Similarity", "StatisticalPseudoLabels",
    "USL",
    "CoxPH", "DeepHit", "DiscreteWeibullRUL", "WeibullRUL",
]

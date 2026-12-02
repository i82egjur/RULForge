"""Trainable recipes for estimating remaining useful life."""

from .direct_regression import (
    DeepEnsembleRegression, DirectRegression, FlipoutRegression, HeteroscedasticRegression,
    LocalReparameterizationRegression, MCDropoutRegression, RadialVariationalRegression, RVE,
)
from .pseudo_label import StatisticalPseudoLabels
from .representation_learning import AE, CBHRL, CVAE, KIDM, KoopmanVAE, RBM, RVAE, SAMSVAE, Siamese, SRGAN, SSL, USL
from .similarity import Similarity
from .survival import CoxPH, DeepHit, DiscreteWeibullRUL, WeibullRUL

__all__ = [
    "AE", "CBHRL", "CoxPH", "CVAE", "DeepEnsembleRegression", "DeepHit", "DirectRegression",
    "DiscreteWeibullRUL", "FlipoutRegression", "HeteroscedasticRegression", "KIDM", "KoopmanVAE",
    "LocalReparameterizationRegression", "MCDropoutRegression", "RadialVariationalRegression",
    "RBM", "RVAE", "RVE", "SAMSVAE", "Siamese", "Similarity", "SRGAN", "SSL",
    "StatisticalPseudoLabels", "USL", "WeibullRUL",
]

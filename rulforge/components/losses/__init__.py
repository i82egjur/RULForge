"""Public losses for composing RULForge models."""

from ..direct_regression.losses.graph import graph_smoothness
from ..direct_regression.losses.graph import pooling_kl
from ..direct_regression.losses.variational import bayesian_gaussian
from ..direct_regression.losses.variational import negative_weight_elbo
from ..generic.losses.crps import CRPSLoss
from ..generic.losses.gaussian import GaussianKL
from ..generic.losses.mae import MAELoss
from ..generic.losses.nll import NLLLoss
from ..generic.losses.smooth_l1 import SmoothL1Loss
from ..generic.losses.squared_error import SquaredErrorLoss
from ..generic.losses.variational import variational_mse
from ..representation_learning.generative.losses.censored_adversarial import gan_censored
from ..representation_learning.generative.losses.energy import rbm_contrastive_divergence
from ..representation_learning.generative.losses.evidential import evidential_nll
from ..representation_learning.generative.losses.sequential import sequential_elbo
from ..representation_learning.metric_learning.losses.contrastive import supcr_loss
from ..representation_learning.metric_learning.losses.dynamics import koopman_consistency
from ..representation_learning.metric_learning.losses.paired import siamese_mae
from ..representation_learning.metric_learning.losses.regularization import ewc_penalty
from ..representation_learning.metric_learning.losses.temporal import TemporalDisplacementCRPSLoss
from ..similarity.losses.reconstruction import similarity_reconstruction
from ..survival.losses.cox import CoxLikelihood
from ..survival.losses.discrete import DiscreteLikelihood
from ..survival.losses.weibull import WeibullLikelihood
from torch.nn import BCEWithLogitsLoss

__all__ = [
    "BCEWithLogitsLoss",
    "CRPSLoss",
    "CoxLikelihood",
    "DiscreteLikelihood",
    "GaussianKL",
    "MAELoss",
    "NLLLoss",
    "SmoothL1Loss",
    "SquaredErrorLoss",
    "TemporalDisplacementCRPSLoss",
    "WeibullLikelihood",
    "bayesian_gaussian",
    "evidential_nll",
    "ewc_penalty",
    "gan_censored",
    "graph_smoothness",
    "koopman_consistency",
    "negative_weight_elbo",
    "pooling_kl",
    "rbm_contrastive_divergence",
    "sequential_elbo",
    "siamese_mae",
    "similarity_reconstruction",
    "supcr_loss",
    "variational_mse",
]

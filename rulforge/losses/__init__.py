"""Differentiable objectives and discovery for RUL training."""

from .base import BaseLoss
from .regression.evidential import evidential_nll
from .regression.censored_adversarial import gan_censored
from .pretraining.contrastive import supcr_loss
from .regression.crps import CRPSLoss, empirical_crps
from .regression.crps import gaussian_crps
from .regression.nll import NLLLoss, gaussian_nll
from .regression.mae import MAELoss
from .regression.smooth_l1 import SmoothL1Loss
from .regularization.penalties import ewc_penalty
from .regularization.penalties import graph_smoothness
from .pretraining.dynamics import koopman_consistency
from .pretraining.energy import rbm_contrastive_divergence
from .pretraining.paired import siamese_mae, similarity_reconstruction
from .pretraining.temporal import TemporalDisplacementCRPSLoss
from .pretraining.variational import bayesian_gaussian, negative_weight_elbo, sequential_elbo, variational_mse
from .regularization.gaussian import pooling_kl, sampled_kl, standard_kl_scale
from .survival.discrete import binary_survival_nll, deephit_ranking, discrete_nll, piecewise_nll
from .survival.cox import cox_cc_nll, cox_ph_nll, cox_time_nll
from .survival.weibull import weibull_nll

from .registry import (
    LossRegistry,
    _REGISTRY,
    available_losses,
    _factory,
    build_loss,
    loss_selection,
    stage_group,
    stage_options,
    stage_loss,
    validate_stages,
)

from .regression.squared_error import SquaredErrorLoss

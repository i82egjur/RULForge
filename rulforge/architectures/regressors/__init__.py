"""Point, Gaussian, Bayesian and evidential prediction heads."""

from .base import BaseRegressor

from .survival.survival_head import SurvivalHead
from .survival.weibull_ph import WeibullPHHead

"""Differentiable objectives shared across recipes."""

from .crps import CRPSLoss, empirical_crps, gaussian_crps
from .mae import MAELoss
from .nll import NLLLoss, gaussian_nll
from .smooth_l1 import SmoothL1Loss
from .squared_error import SquaredErrorLoss
from .variational import variational_mse

__all__ = ["CRPSLoss", "MAELoss", "NLLLoss", "SmoothL1Loss", "SquaredErrorLoss",
           "empirical_crps", "gaussian_crps", "gaussian_nll", "variational_mse"]

"""Generative, energy-based and adversarial representation methods."""

from .adversarial import SRGAN
from .cvae.cvae import CVAE
from .energy_based.rbm import RBM
from .rvae import RVAE
from .sam_svae.sam_svae import SAMSVAE

__all__ = ["CVAE", "RBM", "RVAE", "SAMSVAE", "SRGAN"]

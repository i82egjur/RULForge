"""Optimization policies for single, alternating and coordinated updates."""

from .standard import Standard, OPTIMIZERS, SCHEDULERS, optimization, cnn_optimizer
from .optimizer_sequence import OptimizerSequence
from .alternating import Alternating
from .coordinated import Coordinated

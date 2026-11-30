"""Bayesian RUL methods."""
from .flipout_lstm.flipout_lstm import BayesianLSTM
from .bayesrul.bayesrul import BayesRUL

__all__ = ['BayesianLSTM', 'BayesRUL']

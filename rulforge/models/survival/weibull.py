"""Continuous Weibull time-to-event likelihood for residual life."""
from .base import SurvivalRUL


class WeibullRUL(SurvivalRUL):
    """Continuous Weibull time-to-event likelihood for residual life."""

    _kind = 'weibull'
    _losses = ('weibull_nll',)
    _reference = ('Martinsson (2017), WTTE-RNN.',
                  'https://hdl.handle.net/20.500.12380/253611')

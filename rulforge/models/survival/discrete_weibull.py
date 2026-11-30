"""Unit-interval Weibull time-to-event likelihood for integer durations."""
from .base import SurvivalRUL


class DiscreteWeibullRUL(SurvivalRUL):
    """Unit-interval Weibull time-to-event likelihood for integer durations."""

    _kind = 'weibull_discrete'
    _losses = ('weibull_nll',)
    _reference = ('Martinsson (2017), WTTE-RNN.',
                  'https://hdl.handle.net/20.500.12380/253611')

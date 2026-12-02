"""Unit-interval Weibull time-to-event likelihood for integer durations."""
from rulforge.methods.survival.base import SurvivalRUL
from rulforge.methods.survival.weibull import _weibull_objective


class DiscreteWeibullRUL(SurvivalRUL):
    """Unit-interval Weibull time-to-event likelihood for integer durations."""

    _kind = 'weibull_discrete'
    _losses = ('weibull_nll',)
    _objective = staticmethod(_weibull_objective)
    _reference = ('Martinsson (2017), WTTE-RNN.',
                  'https://hdl.handle.net/20.500.12380/253611')

"""Fit a radial weight posterior and integrate sampled conditional forecasts."""

from rulforge.methods.direct_regression.probabilistic._gaussian import _GaussianRegression


class RadialVariationalRegression(_GaussianRegression):
    """Fit a radial weight posterior and integrate sampled conditional forecasts."""

    _preset = "bayesrul_rad"

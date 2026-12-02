"""Fit a Gaussian weight posterior using local reparameterization."""

from rulforge.methods.direct_regression.probabilistic._gaussian import _GaussianRegression


class LocalReparameterizationRegression(_GaussianRegression):
    """Fit a Gaussian weight posterior using local reparameterization."""

    _preset = "bayesrul_lrt"

"""Integrate multiple conditional Gaussians sampled with dropout."""

from rulforge.methods.direct_regression.probabilistic._gaussian import _GaussianRegression


class MCDropoutRegression(_GaussianRegression):
    """Integrate multiple conditional Gaussians sampled with dropout."""

    _preset = "bayesrul_mcd"

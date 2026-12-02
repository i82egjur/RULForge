"""Learn conditional Gaussian location and scale."""

from rulforge.methods.direct_regression.probabilistic._gaussian import _GaussianRegression


class HeteroscedasticRegression(_GaussianRegression):
    """Learn conditional Gaussian location and scale."""

    _preset = "bayesrul_hnn"

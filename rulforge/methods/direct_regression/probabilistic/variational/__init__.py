"""Direct regression with Bayesian weight posteriors."""

from .flipout import FlipoutRegression
from .local_reparameterization import LocalReparameterizationRegression
from .radial import RadialVariationalRegression

__all__ = ["FlipoutRegression", "LocalReparameterizationRegression", "RadialVariationalRegression"]

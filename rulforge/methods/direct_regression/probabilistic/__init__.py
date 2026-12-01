"""Direct regression with distributions over remaining useful life."""

from .deep_ensemble import DeepEnsembleRegression
from .heteroscedastic import HeteroscedasticRegression
from .mc_dropout import MCDropoutRegression
from .rve import RVE
from .variational import FlipoutRegression, LocalReparameterizationRegression, RadialVariationalRegression

__all__ = ["DeepEnsembleRegression", "HeteroscedasticRegression", "MCDropoutRegression",
           "RVE", "FlipoutRegression", "LocalReparameterizationRegression", "RadialVariationalRegression"]

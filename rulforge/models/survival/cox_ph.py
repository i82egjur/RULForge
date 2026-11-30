"""Cox proportional hazards at one common landmark with a Breslow baseline."""
from .base import SurvivalRUL


class CoxPH(SurvivalRUL):
    """Cox proportional hazards at one common landmark with a Breslow baseline."""

    _kind = 'cox_ph'
    _losses = ('cox_ph_nll',)
    _reference = ('Katzman et al. (2018), DeepSurv.',
                  'https://doi.org/10.1186/s12874-018-0482-1')

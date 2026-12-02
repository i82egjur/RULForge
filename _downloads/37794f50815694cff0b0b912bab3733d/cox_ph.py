"""Cox proportional hazards at one common landmark with a Breslow baseline."""
from rulforge.components.survival.losses.cox import cox_ph_nll
from rulforge.methods.survival.base import SurvivalRUL


class CoxPH(SurvivalRUL):
    """Cox proportional hazards at one common landmark with a Breslow baseline."""

    _kind = 'cox_ph'
    _losses = ('cox_ph_nll',)
    _reference = ('Katzman et al. (2018), DeepSurv.',
                  'https://doi.org/10.1186/s12874-018-0482-1')


    @staticmethod
    def _objective(output, data, fitted, options):
        return cox_ph_nll(output, data["duration"], data["event"])

"""Cox proportional hazards at one common landmark with a Breslow baseline."""
from rulforge.components.survival.losses.cox import cox_ph_nll
from rulforge.methods.survival.base import SurvivalRUL


class CoxPH(SurvivalRUL):
    """Cox proportional hazards at one common landmark with a Breslow baseline.

    Parameters
    ----------
    epochs : int
        Maximum number of supervised training epochs.
    batch_size : int
        Maximum number of observations in a training mini-batch.
    learning_rate : float
        Learning rate for the primary training stage.
    lr : float or None, optional
        Historical spelling of learning_rate for existing callers.
    encoder : str or torch.nn.Module
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    head : str or torch.nn.Module or None
        Survival prediction head with the output width required by the
        likelihood. None builds a linear head.
    representation_size : int or None
        Width of the default survival representation supplied to the
        prediction head.
    feature_extractor : FeatureExtractor or None
        Sensor feature transformation applied to each window before learned
        encoding.
    window_size : int or None
        Number of time steps in each window created from raw trajectories.
    bins : None
        This continuous-time formulation requires None.
    optimizer : str or None
        Use Adam or SGD. None selects Adam.
    seed : int
        Random seed for initialization and fitting.
    device : str or torch.device or None
        PyTorch device used for training and prediction. None uses the
        library's device selection.
    """

    _kind = 'cox_ph'
    _losses = ('cox_ph_nll',)
    _reference = ('Katzman et al. (2018), DeepSurv.',
                  'https://doi.org/10.1186/s12874-018-0482-1')


    @staticmethod
    def _objective(output, data, fitted, options):
        return cox_ph_nll(output, data["duration"], data["event"])

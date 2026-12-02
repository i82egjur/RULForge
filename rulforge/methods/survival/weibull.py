"""Continuous Weibull time-to-event likelihood for residual life."""
import torch

from rulforge.components.survival.losses.weibull import time_density_nll, weibull_nll, weibull_parameters
from rulforge.methods.survival.base import SurvivalRUL


def _weibull_objective(output, data, fitted, options):
    kind, scale = fitted["kind"], fitted["scale"]
    observed = output.new_tensor(data["duration"] / scale)
    indicator = torch.as_tensor(data["event"], dtype=torch.long, device=output.device)
    alpha, beta = weibull_parameters(output, kind)
    step = 1 / scale if kind == "weibull_discrete" else None
    loss = weibull_nll(alpha, beta, observed, indicator, step)
    if step is None:
        loss = time_density_nll(loss, indicator, scale)
    return (loss * output.new_tensor(data["weight"])).mean()


class WeibullRUL(SurvivalRUL):
    """Continuous Weibull time-to-event likelihood for residual life.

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

    _kind = 'weibull'
    _losses = ('weibull_nll',)
    _objective = staticmethod(_weibull_objective)
    _reference = ('Martinsson (2017), WTTE-RNN.',
                  'https://hdl.handle.net/20.500.12380/253611')

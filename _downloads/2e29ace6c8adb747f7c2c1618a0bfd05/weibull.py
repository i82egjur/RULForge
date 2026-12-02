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
    """Continuous Weibull time-to-event likelihood for residual life."""

    _kind = 'weibull'
    _losses = ('weibull_nll',)
    _objective = staticmethod(_weibull_objective)
    _reference = ('Martinsson (2017), WTTE-RNN.',
                  'https://hdl.handle.net/20.500.12380/253611')

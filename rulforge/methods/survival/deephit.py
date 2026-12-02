"""Single-event DeepHit with censored likelihood and comparable-pair ranking."""
import numpy as np
import torch

from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.survival.losses.discrete import (
    deephit_ranking, discrete_indices, discrete_log_mass, discrete_nll,
)

from rulforge.methods.survival.base import SurvivalRUL


class DeepHit(SurvivalRUL):
    """Single-event PMF and ranking loss with caller-supplied mixing and temperature.

    Parameters
    ----------
    bins : int
        Number of intervals used to discretize residual survival time where
        required by the likelihood or prediction grid.
    likelihood_weight : float
        Weight of the discrete likelihood in the DeepHit objective. The
        ranking weight is one minus this value.
    sigma : float
        Positive temperature in the comparable-pair ranking penalty.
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
    optimizer : str or None
        Use Adam or SGD. None selects Adam.
    seed : int
        Random seed for initialization and fitting.
    device : str or torch.device or None
        PyTorch device used for training and prediction. None uses the
        library's device selection.
    """

    _kind = "deephit"
    _losses = ("discrete_nll", "deephit_ranking")
    _reference = ("Lee et al. (2018), DeepHit.",
                  "https://doi.org/10.1609/AAAI.V32I1.11842")
    _example_options = ", bins=12, likelihood_weight=0.5, sigma=0.1"

    def __init__(self, *, bins, likelihood_weight, sigma, epochs, batch_size, learning_rate=None, lr=None, encoder="lstm",
                 projector="original", head=None, representation_size=None, feature_extractor=None,
                 window_size=None, optimizer=None, seed=0, device=None):
        if not 0 < likelihood_weight <= 1:
            raise ValueError("likelihood_weight must lie in (0, 1]")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, encoder=encoder, projector=projector,
            head=head, representation_size=representation_size, feature_extractor=feature_extractor,
            window_size=window_size, optimizer=optimizer, seed=seed, device=device, bins=bins)
        self._options.update(likelihood_weight=likelihood_weight, sigma=sigma)


    @staticmethod
    def _objective(output, data, fitted, options):
        duration, event = data["duration"], data["event"]
        event_bin, survived = discrete_indices(fitted["edges"], duration)
        observed = torch.as_tensor(event_bin, dtype=torch.long, device=output.device)
        completed = torch.as_tensor(survived, dtype=torch.long, device=output.device)
        indicator = torch.as_tensor(event, dtype=torch.long, device=output.device)
        log_mass = discrete_log_mass(output, "deephit")
        loss = discrete_nll(log_mass, observed, completed, indicator)
        rank = deephit_ranking(log_mass, event_bin, survived, duration, event, options["sigma"])
        alpha = options["likelihood_weight"]
        return add_weighted_terms(alpha * loss.mean(), (1 - alpha, rank))

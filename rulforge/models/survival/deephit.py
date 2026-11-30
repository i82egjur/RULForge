"""Single-event DeepHit with censored likelihood and comparable-pair ranking."""
import numpy as np

from .base import SurvivalRUL


class DeepHit(SurvivalRUL):
    """Single-event PMF and ranking loss with caller-supplied mixing and temperature."""

    _kind = "deephit"
    _losses = ("discrete_nll", "deephit_ranking")
    _reference = ("Lee et al. (2018), DeepHit.",
                  "https://doi.org/10.1609/AAAI.V32I1.11842")
    _example_options = ", bins=12, likelihood_weight=0.5, sigma=0.1"

    def __init__(self, *, bins, likelihood_weight, sigma, epochs, batch_size, lr, encoder="lstm",
                 projector="original", representation_size=None, feature_extractor=None,
                 window_size=None, optimizer=None, seed=0, device=None):
        if not 0 < likelihood_weight <= 1:
            raise ValueError("likelihood_weight must lie in (0, 1]")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr, encoder=encoder, projector=projector,
            representation_size=representation_size, feature_extractor=feature_extractor,
            window_size=window_size, optimizer=optimizer, seed=seed, device=device, bins=bins)
        self._options.update(likelihood_weight=likelihood_weight, sigma=sigma)

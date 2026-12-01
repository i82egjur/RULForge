"""Collect conditional Gaussians and report their predictive mixture."""

import numpy as np

from rulforge.components.generic.inference.distributions import gaussian_moments
from rulforge.core.inference.batches import collect_predictions


def gaussian_mixture(columns, scale):
    loc, std = (np.concatenate(parts, axis=1).astype(np.float64) * scale for parts in columns)
    return dict(kind="gaussian_mixture", loc=loc, scale=std)


def conditional_gaussian_forecast(model, loader, scale, device):
    """Report the mixture, its moments and optional predictive draws."""
    options = getattr(model, "rul_config", {}).get("inference", {})
    draws = options.get("draws") or 1
    convention = options.get("variance_convention", "population")

    def batch(candidate, x, y):
        loc, std = candidate.predict_conditionals(x, draws=draws)
        return y, (), (loc.reshape(loc.size(0), -1), std.reshape(std.size(0), -1))

    def summarize(columns, scale):
        distribution = gaussian_mixture(columns, scale)
        loc, std = distribution["loc"], distribution["scale"]
        moments = gaussian_moments(loc, std, convention)
        mean = moments.pop("mean")
        if len(loc) == 1:
            distribution = dict(kind="gaussian", mean=mean, std=std[0])
        result = dict(distribution=distribution, y_pred=mean,
                      uncertainty=dict(moments, variance_convention=convention))
        count = options.get("predictive_samples", 0)
        if count:
            indexes = np.arange(loc.shape[1])
            members = np.random.randint(len(loc), size=(count, len(indexes)))
            result["predictive_samples"] = np.random.normal(loc[members, indexes], std[members, indexes])
        return result

    # Ensembles move one member at a time. Individual weight/dropout predictors
    # already control and restore their evaluation modes.
    return collect_predictions(model, loader, scale, device, batch, summarize, evaluate=False)

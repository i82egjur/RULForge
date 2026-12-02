"""Predict empirical RUL distributions from sampled latent representations."""

from rulforge.components.generic.inference.distributions import sampled_forecast
from rulforge.core.inference.batches import collect_predictions


def latent_sample_forecast(model, loader, scale, device, draws):
    def batch(candidate, x, y):
        prediction, latent, *_ = candidate(x, n_samples=draws)
        return y, (latent.mean(dim=0),), (prediction.reshape(-1, y.numel()),)

    return collect_predictions(model, loader, scale, device, batch, sampled_forecast)

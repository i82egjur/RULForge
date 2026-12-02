"""Point and Gaussian window forecast contracts shared by several methods."""

import numpy as np

from rulforge.core.inference.batches import collect_predictions


def label_scale(value):
    """Resolve the target scale supplied by a sampler."""
    if value is None:
        return 1.
    return float(value[0] if isinstance(value, (tuple, list)) else value)


def forward_with_latents(model, x):
    if hasattr(model, "predict_with_representation"):
        output, latent = model.predict_with_representation(x)
        return output, (latent.reshape(x.size(0), -1),)
    return model(x), ()


def point_batch(model, x, y):
    output, latents = forward_with_latents(model, x)
    point = output[0] if isinstance(output, tuple) else output
    return y, latents, (point.reshape(-1),)


def point_result(columns, scale):
    return dict(y_pred=np.concatenate(columns[0]).astype(np.float64) * scale)


def point_forecast(model, loader, scale, device):
    return collect_predictions(model, loader, scale, device, point_batch, point_result)


def gaussian_batch(model, x, y):
    (mean, std), latents = forward_with_latents(model, x)
    return y, latents, (mean.reshape(-1), std.reshape(-1))


def gaussian_result(columns, scale):
    mean, std = (np.concatenate(parts) * scale for parts in columns)
    return dict(distribution=dict(kind="gaussian", mean=mean, std=std))


def gaussian_forecast(model, loader, scale, device):
    return collect_predictions(model, loader, scale, device, gaussian_batch, gaussian_result)

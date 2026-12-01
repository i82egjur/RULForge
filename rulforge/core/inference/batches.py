"""Run inference batches and collect results in observation order."""

import numpy as np
import torch

from rulforge.core.device import move_batch


def prediction_batches(loader, predict):
    """Call a prediction procedure for each batch without building gradients."""
    with torch.no_grad():
        yield from map(predict, loader)


def collect_predictions(model, loader, scale, device, predict, summarize, *, evaluate=True):
    """Collect tensor columns and pass them to the forecast's summarizer.

    Each prediction returns its targets, zero or more representation tensors,
    and one tensor per forecast column. The recipe owns the output format and
    chooses the concatenation axis for deterministic and stochastic outputs.
    """
    if evaluate:
        model.to(device).eval()

    def predict_batch(batch):
        x, y, *_ = batch
        return predict(model, move_batch(x, device), y)

    targets, representations, columns = [], [], []
    for target, latents, output in prediction_batches(loader, predict_batch):
        targets.append(target.cpu().numpy().reshape(-1))
        representations.extend(latent.cpu().numpy() for latent in latents)
        if not columns:
            columns = [[] for _ in output]
        for column, value in zip(columns, output):
            column.append(value.cpu().numpy())
    if not targets:
        raise ValueError("Evaluation loader has no targets")
    return dict(y_true=np.concatenate(targets).astype(np.float64) * scale,
                representations=np.concatenate(representations) if representations else None,
                **summarize(columns, scale))

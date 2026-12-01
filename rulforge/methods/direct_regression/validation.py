"""Dataset-level scores used to select point-prediction checkpoints."""
import numpy as np
import torch

from rulforge.core.inference.batches import prediction_batches
from rulforge.core.tensors import RULTargets
from rulforge.evaluation import Evaluator


def point_validation_score(model, loader, scale, device, predict=None, criterion=None):
    """Apply a point criterion to all validation targets in original units.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    loader : iterable or None
        Batches matching the model's sampling contract.
    scale : float
        Multiplicative factor converting normalized RUL values to their
        original units.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU.
    predict : callable or None
        Optional point-prediction function. None calls the model directly.
        Default is ``None``.
    criterion : callable or None
        Point loss applied to the complete original-unit validation vectors.
        None uses RMSE. Default is ``None``.

    Returns
    -------
    float
        Point score computed over the entire validation split in original
        target units.
    """

    model.eval()
    predict = model if predict is None else predict

    def score_batch(batch):
        inputs, target, *_ = batch
        point = predict(inputs.to(device))
        point = point[0] if isinstance(point, tuple) else point
        point, target = RULTargets.paired_vectors(point, target)
        return point.cpu().numpy(), target.cpu().numpy()

    predictions, targets = [], []
    for point, target in prediction_batches(loader, score_batch):
        predictions.append(point)
        targets.append(target)
    if not targets:
        raise ValueError("Validation loader has no targets")
    target = np.concatenate(targets) * scale
    point = np.concatenate(predictions) * scale
    if criterion is not None:
        return criterion(torch.from_numpy(point.astype(np.float64)),
                         torch.from_numpy(target.astype(np.float64))).item()
    report = Evaluator().evaluate(target, point,
                                  metrics=["rmse"], partition="validation")
    return report["metrics"]["deterministic"]["rmse"]["value"]

"""Shared utilities for supervised fitting on CPU or CUDA."""
from contextlib import contextmanager

import torch


DROPOUT_LAYERS = tuple(getattr(torch.nn, name) for name in
                 ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "FeatureAlphaDropout")
                 if hasattr(torch.nn, name))


def select_device(device=None):
    """Resolve an explicit device or auto-select CUDA for experiment scripts."""
    return torch.device(device if device is not None else
                        ("cuda" if torch.cuda.is_available() else "cpu"))


def snapshot_state(model):
    state = model.state_dict()
    for name, value in state.items():
        state[name] = value.detach().cpu().clone()
    return state


class BestCheckpoint:
    """Track strict validation-loss improvements and restore the best weights."""
    def __init__(self, patience):
        self.patience = patience
        self.score = float("inf")
        self.state = None
        self.stale = 0

    def observe(self, model, score):
        if score < self.score:
            self.score, self.state = float(score), snapshot_state(model)
            self.stale = 0
            return True
        self.stale += 1
        return False

    @property
    def should_stop(self):
        return self.stale > 0 and self.stale >= self.patience

    def restore(self, model):
        if self.state is not None:
            model.load_state_dict(self.state)


def paired_vectors(prediction, target):
    """Require one scalar prediction per target and prevent broadcasting."""
    prediction, target = prediction.reshape(-1), target.reshape(-1)
    if prediction.shape != target.shape:
        raise ValueError("Expected one prediction per target, got {} and {}".format(
            tuple(prediction.shape), tuple(target.shape)))
    return prediction, target


def binary_event_targets(rul, thresholds):
    """Append event columns for each strict RUL threshold, in mapping order.

    Parameters
    ----------
    rul : torch.Tensor
        Point labels in the units used by the training objective.
    thresholds : mapping
        Event names mapped to strictly evaluated RUL cutoffs in training units.

    Returns
    -------
    torch.Tensor
        Matrix (batch, 1 + events) with RUL followed by binary target columns.
    """
    rul = rul.reshape(-1)
    columns = [(rul < threshold).type_as(rul) for threshold in thresholds.values()]
    return torch.stack([rul] + columns, dim=1)


@contextmanager
def inference_mode(model, dropout=False):
    """Temporarily evaluate a model, with optional stochastic dropout.

    Parameters
    ----------
    model : torch.nn.Module
        Module whose training flags will be restored on exit.
    dropout : bool, optional
        Enable explicit dropout while normalization stays in evaluation mode.
    """
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        if dropout:
            for module, _ in modes:
                if isinstance(module, DROPOUT_LAYERS):
                    module.training = True
        yield
    finally:
        for module, training in modes:
            module.training = training

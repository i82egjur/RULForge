"""Capture, restore and write training state."""

import os
from inspect import signature
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


_LOAD_OPTIONS = {"weights_only": False} if "weights_only" in signature(torch.load).parameters else {}


def load_trusted_checkpoint(path, *, map_location):
    """Load a trusted checkpoint containing tensors and scientific metadata."""
    return torch.load(str(path), map_location=map_location, **_LOAD_OPTIONS)


def snapshot_state(model):
    """Take an independent CPU copy of the model's state."""
    state = model.state_dict()
    for name, value in state.items():
        state[name] = value.detach().cpu().clone()
    return state


class BestCheckpoint:
    """Track strict validation-loss improvements and restore the best weights."""

    def __init__(self, patience, initial_score=float("inf")):
        self.patience = patience
        self.score = initial_score
        self.state = None
        self.stale = 0

    def observe(self, model, score):
        if score < self.score:
            self.score, self.state = float(score), snapshot_state(model)
            self.stale = 0
        else:
            self.stale += 1

    @property
    def should_stop(self):
        return self.patience is not None and self.stale > 0 and self.stale >= self.patience

    def restore(self, model):
        if self.state is not None:
            model.load_state_dict(self.state)


def save_checkpoint(path, modules, history, stage_state, experiment=None):
    """Persist module weights, trainability and the supplied experiment state."""
    states = {name: module.state_dict() for name, module in modules.items()}
    trainable = {name: {key: p.requires_grad for key, p in module.named_parameters()}
                 for name, module in modules.items()}
    state = dict(modules=states, trainable=trainable, history=history,
                 stage_state=stage_state, experiment=experiment)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=str(path.parent), delete=False) as stream:
        temporary = stream.name
    try:
        torch.save(state, temporary)
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def restore_modules(checkpoint, modules):
    """Restore weights and trainability to matching modules."""
    for name, module in modules.items():
        module.load_state_dict(checkpoint["modules"][name])
        flags = checkpoint["trainable"][name]
        for key, parameter in module.named_parameters():
            parameter.requires_grad_(flags[key])

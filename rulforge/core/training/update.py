"""Execute one gradient update with optional post-backward processing."""

import math

from rulforge.core.device import move_batch


def gradient_update(optimizer, objective, after_backward=None):
    optimizer.zero_grad()
    loss = objective()
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite training objective")
    loss.backward()
    if after_backward is not None:
        after_backward()
    optimizer.step()
    return value


def stage_update(stage, batch, optimizer, device):
    """Execute a stage's batch objective through the configured update policy."""
    parameters = stage.model.parameters if stage.clip_parameters is None else stage.clip_parameters
    return stage.optimization.update(
        optimizer, lambda: stage.objective(stage.model, move_batch(batch, device)), parameters())

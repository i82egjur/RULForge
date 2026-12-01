"""Shared batch execution and staged optimization."""

import logging
import math

import torch

from rulforge.core.training.checkpoint import BestCheckpoint

LOGGER = logging.getLogger(__name__)


def training_epochs(model, epochs, batches, step, start_epoch=None):
    """Enter training mode and run the supplied batch procedure each epoch."""
    for epoch in range(1, epochs + 1):
        model.train()
        if start_epoch is not None:
            start_epoch(epoch)
        yield epoch, map(step, batches())


def fit_stages(stages, device, history, step):
    """Run stages in recipe order and release models when requested."""
    for stage in stages:
        try:
            fit_stage(stage, device, history, step)
        finally:
            if stage.release_to_cpu:
                stage.model.cpu()


def fit_stage(stage, device, history, step):
    """Execute a stage with its supplied objective and validation policies."""
    if stage.epochs < 1:
        raise ValueError("At least one epoch is required for " + stage.name)
    stage.model.to(device)
    parameters = list(stage.parameters(stage.model))
    if not parameters:
        raise ValueError("No trainable parameters for " + stage.name)
    optimizer, scheduler = stage.optimization.configure(parameters)
    best = BestCheckpoint(stage.patience, stage.initial_score)
    checkpoint_model = stage.model if stage.checkpoint_model is None else stage.checkpoint_model

    def batches():
        accept = getattr(stage.optimization, "accept_batch", None)
        return stage.train if accept is None else filter(accept, stage.train)

    for epoch, updates in training_epochs(stage.model, stage.epochs, batches,
                                          lambda batch: step(stage, batch, optimizer), stage.start_epoch):
        steps, total = 0, 0.
        for value in updates:
            total += value
            steps += 1
        if not steps:
            raise ValueError("No usable batches for " + stage.name)
        score = None
        if stage.validate is not None:
            if stage.validation_mode is None:
                stage.model.eval()
            else:
                stage.validation_mode(stage.model)
            with torch.no_grad():
                score = float(stage.validate(stage.model))
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation objective for " + stage.name)
            if (stage.restore_best or stage.patience is not None) and (
                    epoch > stage.warmup or stage.epochs <= stage.warmup):
                best.observe(checkpoint_model, score)
        mean_loss = total / steps
        history.append(dict(stage=stage.name, epoch=epoch, training_loss=mean_loss, validation=score))
        LOGGER.info("%s epoch %d: training %.6f, validation %s", stage.name, epoch, mean_loss, score)
        if scheduler is not None and (stage.schedule_before_stop or not best.should_stop):
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if score is not None:
                    scheduler.step(score)
            else:
                scheduler.step()
        if best.should_stop or (stage.stopping_policy and stage.stopping_policy(score)):
            break
    if stage.restore_best:
        best.restore(checkpoint_model)

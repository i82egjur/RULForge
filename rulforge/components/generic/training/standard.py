"""Single-objective optimization with native PyTorch optimizers and schedulers."""

from functools import partial

import torch

from rulforge.core.training.update import gradient_update


OPTIMIZERS = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop, "sgd": torch.optim.SGD}
SCHEDULERS = {"plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
              "step": torch.optim.lr_scheduler.StepLR}


class Standard:
    """Apply one gradient update per batch.

    `factory` creates a native optimizer from the selected parameters.
    `scheduler`, when supplied, builds a native scheduler for that optimizer.
    Set `clip` for gradient clipping by norm or by value (`clip_kind="value"`).
    `skip_singletons` skips batches with one observation.

    Parameters
    ----------
    factory : callable
        Build an optimizer from the trainable parameters.
    scheduler : callable or None
        Build a scheduler from the optimizer.
    clip : float or None
        Maximum gradient magnitude under the selected clipping mode.
    skip_singletons : bool
        Skip updates from batches with one observation.
    clip_kind : str
        Choose norm clipping with ``norm`` or elementwise clipping with ``value``.
    """
    def __init__(self, factory, scheduler=None, clip=None, skip_singletons=False, clip_kind="norm"):
        self.factory = factory
        self.scheduler = scheduler
        self.clip = clip
        self.clip_kind = clip_kind
        self.skip_singletons = skip_singletons

    def configure(self, parameters):
        """Build the optimizer and its optional learning-rate schedule.

        Parameters
        ----------
        parameters : iterable
            Trainable parameters or PyTorch optimizer parameter groups.

        Returns
        -------
        tuple
            Optimizer and scheduler, with None when scheduling is disabled.
        """
        optimizer = self.factory(parameters)
        return optimizer, self.scheduler(optimizer) if self.scheduler is not None else None

    def accept_batch(self, batch):
        """Check whether the leading observation axis is suitable for training.

        Parameters
        ----------
        batch : sequence
            Batch inputs followed by any targets or metadata, with observations
            along the first axis of the input tensor.

        Returns
        -------
        bool
            False for one observation when singleton batches are disabled.
        """
        return not self.skip_singletons or len(batch[0]) != 1

    def update(self, optimizer, objective, parameters):
        """Backpropagate and take one optimizer step.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Optimizer whose parameters receive the update.
        objective : callable
            Zero-argument callable returning a finite scalar loss tensor.
        parameters : iterable
            Parameters selected for gradient clipping if clipping is enabled.

        Returns
        -------
        float
            Scalar loss before the parameter update.
        """
        def clip_gradients():
            if self.clip_kind == "value":
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.detach().clamp_(-self.clip, self.clip)
            else:
                torch.nn.utils.clip_grad_norm_(parameters, self.clip)

        return gradient_update(optimizer, objective, clip_gradients if self.clip is not None else None)


def optimization(config, lr="lr", weight_decay=None, scheduler=None, clip=None,
                 skip_singletons=False, optimizer="adam", options=None, clip_kind="norm"):
    """Translate a preset's fields to the native optimizer and scheduler callables."""
    settings = dict(options or {})
    if weight_decay is not None:
        settings["weight_decay"] = weight_decay
    factory = partial(OPTIMIZERS[optimizer], lr=config[lr], **settings)
    schedule = partial(SCHEDULERS[scheduler], **config["scheduler"]) if scheduler else None
    return Standard(factory, schedule, clip, skip_singletons, clip_kind=clip_kind)

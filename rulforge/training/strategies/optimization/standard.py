"""Optimizer and scheduler factories and batch update policies."""

import math
import torch
from functools import partial


OPTIMIZERS = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop, "sgd": torch.optim.SGD}
SCHEDULERS = {"plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
              "step": torch.optim.lr_scheduler.StepLR}


class Standard:
    """Configure an optimizer and apply one gradient update per batch.

    Parameters
    ----------
    factory : callable
        Optimizer factory accepting an iterable of parameters.
    scheduler : callable or None
        Scheduler or factory used for learning-rate updates. Default is
        ``None``.
    clip : float or None
        Maximum gradient norm when clipping is enabled. Default is ``None``.
    skip_singletons : bool
        Skip single-observation batches during training when enabled. Default
        is ``False``.
    """
    def __init__(self, factory, scheduler=None, clip=None, skip_singletons=False, clip_kind="norm"):
        """See the class documentation for initialization parameters."""
        self.factory = factory
        self.scheduler = scheduler
        self.clip = clip
        self.clip_kind = clip_kind
        self.skip_singletons = skip_singletons

    def configure(self, parameters):
        """Configure.

        Parameters
        ----------
        parameters : iterable
            Model parameters participating in optimization or regularization.
        """
        optimizer = self.factory(parameters)
        return optimizer, self.scheduler(optimizer) if self.scheduler is not None else None

    def update(self, optimizer, objective, parameters):
        """Update.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer or str
            Optimizer instance or registry name, according to the operation.
        objective : callable
            Objective callable used by the training step or loss calculation.
        parameters : iterable
            Model parameters participating in optimization or regularization.
        """
        optimizer.zero_grad()
        loss = objective()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite training objective")
        loss.backward()
        if self.clip is not None:
            if self.clip_kind == "value":
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.detach().clamp_(-self.clip, self.clip)
            else:
                torch.nn.utils.clip_grad_norm_(parameters, self.clip)
        optimizer.step()
        return value

    @staticmethod
    def optimization(config, lr="lr", weight_decay=None, scheduler=None, clip=None,
                     skip_singletons=False, optimizer="adam", options=None, clip_kind="norm"):
        """Build a standard optimization policy from the given configuration.

        Parameters
        ----------
        config : mapping
            Resolved configuration containing the options for this operation.
        lr : float or str
            Learning rate or configuration key that supplies it. Default is
            ``'lr'``.
        weight_decay : float or None
            Optimizer weight-decay setting for the selected parameters. Default is
            ``None``.
        scheduler : callable or None
            Scheduler or factory used for learning-rate updates. Default is
            ``None``.
        clip : float or None
            Maximum gradient norm when clipping is enabled. Default is ``None``.
        skip_singletons : bool
            Skip single-observation batches during training when enabled. Default
            is ``False``.
        optimizer : torch.optim.Optimizer or str
            Optimizer instance or registry name, according to the operation.
            Default is ``'adam'``.
        options : mapping or None
            Additional options forwarded to the selected component. Default is
            ``None``.
        """
        settings = {} if options is None else dict(options)
        if weight_decay is not None:
            settings["weight_decay"] = weight_decay
        factory = partial(OPTIMIZERS[optimizer], lr=config[lr], **settings)
        schedule = partial(SCHEDULERS[scheduler], **config["scheduler"]) if scheduler else None
        return Standard(factory, schedule, clip, skip_singletons, clip_kind=clip_kind)

    @staticmethod
    def cnn_optimizer(model):
        """Construct the historical CNN optimizer over encoder and readout only."""
        groups = [
            {"params": model.encoder.parameters()},
            {"params": model.regressor.parameters()},
        ]
        if model.optim_type == "adam":
            return torch.optim.Adam(groups, lr=model.lr)
        return torch.optim.SGD(groups, lr=model.lr, momentum=0.9, weight_decay=0.01)


optimization = Standard.optimization
cnn_optimizer = Standard.cnn_optimizer

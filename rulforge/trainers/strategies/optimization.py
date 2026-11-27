"""Optimizer and scheduler factories and batch update policies."""
from functools import partial
import math

import torch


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


class OptimizerSequence:
    """Perform one backward pass and step the supplied optimizers in order.

    Parameters
    ----------
    *optimizers : tuple of torch.optim.Optimizer
        Optimizers stepped in the supplied order.
    """
    def __init__(self, *optimizers):
        """See the class documentation for initialization parameters."""
        self.optimizers = optimizers

    def zero_grad(self):
        """Clear gradients for all component optimizers."""
        for optimizer in self.optimizers:
            optimizer.zero_grad()

    def step(self):
        """Step all configured optimizers in order."""
        for optimizer in self.optimizers:
            optimizer.step()


class Alternating(Standard):
    """Configure separate updates for the discriminator and generator.

    Parameters
    ----------
    factory : callable
        Optimizer factory accepting an iterable of parameters.
    discriminator : torch.nn.Module
        Discriminator or generator updated by the alternating policy.
    generator : torch.nn.Module
        Discriminator or generator updated by the alternating policy.
    scheduler : callable or None
        Scheduler or factory used for learning-rate updates.
    clip : float or None
        Maximum gradient norm when clipping is enabled.
    """
    def __init__(self, factory, discriminator, generator, scheduler, clip):
        """See the class documentation for initialization parameters."""
        super().__init__(factory, scheduler, clip)
        self.discriminator, self.generator = discriminator, generator

    def configure(self, parameters):
        """Configure.

        Parameters
        ----------
        parameters : iterable
            Model parameters participating in optimization or regularization.
        """
        discriminator = self.factory(self.discriminator.parameters())
        generator = self.factory(self.generator.parameters()) if self.generator is not None else None
        return (discriminator, generator), self.scheduler(discriminator)

    def update(self, optimizers, objective, parameters):
        """Update.

        Parameters
        ----------
        optimizers : tuple of torch.optim.Optimizer
            Optimizers stepped in the supplied order.
        objective : callable
            Objective callable used by the training step or loss calculation.
        parameters : iterable
            Model parameters participating in optimization or regularization.
        """
        raise TypeError("Alternating optimization requires explicit competing objectives")

    def update_component(self, optimizer, objective, module):
        """Update component.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer or str
            Optimizer instance or registry name, according to the operation.
        objective : callable
            Objective callable used by the training step or loss calculation.
        module : torch.nn.Module
            Module whose parameters participate in the operation.
        """
        return super().update(optimizer, objective, module.parameters())


class Coordinated(Standard):
    """Use a shared loss with independent optimizer settings and update order.

    Parameters
    ----------
    primary : torch.Tensor
        Scalar objective to which the weighted values are added.
    secondary : object
        Optimizer policy for the secondary component.
    clip : float or None
        Maximum gradient norm when clipping is enabled.
    """
    def __init__(self, primary, secondary, clip):
        """See the class documentation for initialization parameters."""
        self.primary, self.secondary = primary, secondary
        self.clip = clip

    def configure(self, parameters):
        """Configure.

        Parameters
        ----------
        parameters : iterable
            Model parameters participating in optimization or regularization.
        """
        optimizer, scheduler = self.primary.configure(parameters[0])
        secondary, _ = self.secondary.configure(parameters[1])
        return OptimizerSequence(optimizer, secondary), scheduler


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

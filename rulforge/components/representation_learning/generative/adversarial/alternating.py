"""Separate optimizers for adversarial objectives."""

from rulforge.components.generic.training.standard import Standard


class Alternating:
    """Configure a discriminator optimizer and an optional generator optimizer.

    Parameters
    ----------
    factory : callable
        Build each optimizer from its component parameters.
    discriminator : torch.nn.Module
        Discriminator optimized during alternating updates.
    generator : torch.nn.Module or None
        Optional generator with a separate optimizer.
    scheduler : callable or None
        Build a scheduler for the discriminator optimizer.
    clip : float or None
        Optional maximum gradient norm for either update.
    """

    def __init__(self, factory, discriminator, generator, scheduler, clip):
        self.policy = Standard(factory, scheduler, clip)
        self.discriminator = discriminator
        self.generator = generator

    def configure(self, parameters):
        """Create separate optimizers for discriminator and generator.

        Parameters
        ----------
        parameters : iterable
            Parameter collection supplied by the standard training protocol.
            Each adversarial optimizer selects parameters from its own module.

        Returns
        -------
        tuple
            Pair of discriminator and generator optimizers and the discriminator
            scheduler. The generator optimizer and scheduler can be None.
        """
        discriminator = self.policy.factory(self.discriminator.parameters())
        generator = None if self.generator is None else self.policy.factory(self.generator.parameters())
        scheduler = None if self.policy.scheduler is None else self.policy.scheduler(discriminator)
        return (discriminator, generator), scheduler

    def update_component(self, optimizer, objective, module):
        """Take one gradient step on the specified adversarial component.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Optimizer for the selected component.
        objective : callable
            Zero-argument callable returning a finite scalar loss tensor.
        module : torch.nn.Module
            Discriminator or generator supplying the parameters to clip.

        Returns
        -------
        float
            Scalar loss before the parameter update.
        """
        return self.policy.update(optimizer, objective, module.parameters())

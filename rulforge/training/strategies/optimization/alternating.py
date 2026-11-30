from .standard import Standard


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

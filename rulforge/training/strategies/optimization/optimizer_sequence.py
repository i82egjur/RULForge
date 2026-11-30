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

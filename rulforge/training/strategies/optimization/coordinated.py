from .standard import Standard
from .optimizer_sequence import OptimizerSequence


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

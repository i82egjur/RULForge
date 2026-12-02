"""Select parameters independently of the representation objective."""


from rulforge.components.representation_learning.fine_tuning.parameter_selection import ParameterSelection


class Joint:
    """Select all parameters for joint optimization."""
    def __call__(self, module):
        """Apply the configured policy.

        Parameters
        ----------
        module : torch.nn.Module
            Module whose parameters participate in the operation.
        """
        return ParameterSelection((module,))(module)

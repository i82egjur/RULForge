"""Select parameters independently of the representation objective."""


class Joint:
    """Select all parameters for joint optimization."""
    def __call__(self, module):
        """Apply the configured policy.

        Parameters
        ----------
        module : torch.nn.Module
            Module whose parameters participate in the operation.
        """
        return [parameter for parameter in module.parameters() if parameter.requires_grad]

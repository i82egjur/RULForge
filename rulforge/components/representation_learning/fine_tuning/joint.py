"""Select parameters independently of the representation objective."""


class Joint:
    """Select all parameters for joint optimization."""
    def __call__(self, module):
        """Apply the configured policy.

        Parameters
        ----------
        module : torch.nn.Module
            Module whose parameters participate in the operation.

        Returns
        -------
        list of torch.nn.Parameter
            Parameters already marked trainable.
        """
        return [parameter for parameter in module.parameters() if parameter.requires_grad]

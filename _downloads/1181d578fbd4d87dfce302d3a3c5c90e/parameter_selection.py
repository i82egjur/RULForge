class ParameterSelection:
    """Freeze designated modules and select trainable parameters in caller order.

    Parameters
    ----------
    selected : iterable of torch.nn.Module
        Modules from which to select currently trainable parameters.
    frozen : iterable of torch.nn.Module
        Modules whose gradients are disabled before selection. Default is
        ``()``.
    """
    def __init__(self, selected, frozen=()):
        """See the class documentation for initialization parameters."""
        self.selected = selected
        self.frozen = frozen

    def __call__(self, model):
        """Apply the configured policy.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        """
        for module in self.frozen:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        return [parameter for module in self.selected for parameter in module.parameters()
                if parameter.requires_grad]

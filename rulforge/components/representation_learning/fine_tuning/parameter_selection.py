class ParameterSelection:
    """Enable selected modules and freeze designated modules.

    Parameters
    ----------
    selected : iterable of torch.nn.Module
        Modules whose trainable parameters are selected.
    frozen : iterable of torch.nn.Module
        Modules whose parameters are marked as frozen. Default is ``()``.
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
            Network supplied by the fine-tuning interface. Selection uses the
            modules bound to this policy.

        Returns
        -------
        list of torch.nn.Parameter
            Parameters still trainable in the selected modules after freezing.
        """
        for module in self.frozen:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        return [parameter for module in self.selected for parameter in module.parameters()
                if parameter.requires_grad]

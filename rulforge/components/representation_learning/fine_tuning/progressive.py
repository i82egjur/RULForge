class Progressive:
    """Release encoder blocks at their scheduled epochs.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    schedule : iterable of tuple
        Pairs of encoder block and one-based epoch at which to unfreeze it.
    """
    def __init__(self, encoder, schedule):
        """See the class documentation for initialization parameters."""
        self.encoder, self.schedule = encoder, schedule

    def __call__(self, model):
        """Apply the configured policy.

        Parameters
        ----------
        model : torch.nn.Module
            Model whose parameters should be registered with the optimizer.

        Returns
        -------
        list of torch.nn.Parameter
            Parameters of the model, including blocks scheduled for later epochs.
        """
        return list(model.parameters())

    def start_epoch(self, epoch):
        """Compute start epoch.

        Parameters
        ----------
        epoch : int
            One-based epoch index in the current stage.

        Returns
        -------
        None
            Update which encoder blocks receive gradients during the epoch.
        """
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        for module, milestone in self.schedule:
            if epoch >= milestone:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

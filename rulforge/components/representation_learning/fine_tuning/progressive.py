class Progressive:
    """Release encoder blocks at their scheduled epochs.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    schedule : mapping
        One-based epochs and corresponding encoder blocks to unfreeze.
    """
    def __init__(self, encoder, schedule):
        """See the class documentation for initialization parameters."""
        self.encoder, self.schedule = encoder, schedule

    def __call__(self, model):
        """Apply the configured policy.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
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

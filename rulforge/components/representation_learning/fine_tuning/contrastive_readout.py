from rulforge.components.representation_learning.fine_tuning.frozen import Frozen


class ReadoutAfterContrastive(Frozen):
    """Preserve the original head-only optimizer after encoder gradients are
    enabled.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture.
    unfreeze_epoch : int
        One-based epoch at which encoder gradients are enabled.
    """
    def __init__(self, encoder, regressor, unfreeze_epoch):
        """See the class documentation for initialization parameters."""
        super().__init__(encoder, regressor)
        self.unfreeze_epoch = unfreeze_epoch
        self.trainable = tuple(parameter for parameter in encoder.parameters() if parameter.requires_grad)

    def start_epoch(self, epoch):
        """Compute start epoch.

        Parameters
        ----------
        epoch : int
            One-based epoch index in the current stage.

        Returns
        -------
        None
            Encoder training mode and gradient flags are updated in place.
        """
        enabled = epoch > self.unfreeze_epoch
        self.encoder.train(enabled)
        for parameter in self.trainable:
            parameter.requires_grad_(enabled)

    def validate(self, model):
        """Validate.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.

        Returns
        -------
        None
            The regressor switches to evaluation mode.
        """
        self.regressor.eval()

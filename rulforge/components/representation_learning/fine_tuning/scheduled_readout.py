from rulforge.components.representation_learning.fine_tuning.contrastive_readout import ReadoutAfterContrastive


class ScheduledReadout(ReadoutAfterContrastive):
    """Manage the configured staged readout schedule.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture.
    config : mapping
        Resolved configuration containing the options for this operation.
    """
    def __init__(self, encoder, regressor, config):
        """See the class documentation for initialization parameters."""
        super().__init__(encoder, regressor, config["unfreeze_epoch"])
        self.step, self.gamma = config["encoder_lr_step"], config["encoder_lr_gamma"]

    def start_epoch(self, epoch):
        """Compute start epoch.

        Parameters
        ----------
        epoch : int
            One-based epoch index in the current stage.

        Returns
        -------
        None
            Update the encoder flags and the learning rate in the selected optimizer.
        """
        super().start_epoch(epoch)
        if epoch > self.unfreeze_epoch:
            readout, encoder = self.optimizers
            for group in encoder.param_groups:
                rate = group["lr"] * (self.gamma if epoch % self.step == 0 else 1.)
                group["lr"] = min(rate, readout.param_groups[0]["lr"])

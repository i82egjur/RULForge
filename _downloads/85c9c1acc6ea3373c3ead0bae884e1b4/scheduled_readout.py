from rulforge.components.representation_learning.fine_tuning.contrastive_readout import ReadoutAfterContrastive


class ScheduledReadout(ReadoutAfterContrastive):
    """Schedule encoder gradients and adjust an existing optimizer's group rates.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture.
    config : mapping
        Resolved unfreezing epoch, rate step interval and rate multiplier.
    optimizers : tuple, optional
        Existing readout and encoder optimizers. The schedule mutates their
        learning rates in place so their state and groups remain intact.
    """
    def __init__(self, encoder, regressor, config, *, optimizers=None):
        """See the class documentation for initialization parameters."""
        super().__init__(encoder, regressor, config["unfreeze_epoch"])
        self.step, self.gamma = config["encoder_lr_step"], config["encoder_lr_gamma"]
        self.optimizers = optimizers

    def start_epoch(self, epoch):
        """Compute start epoch.

        Parameters
        ----------
        epoch : int
            One-based epoch index in the current stage.
        """
        super().start_epoch(epoch)
        if epoch > self.unfreeze_epoch:
            if self.optimizers is None:
                raise RuntimeError("ScheduledReadout requires the existing readout and encoder optimizers")
            readout, encoder = self.optimizers
            for group in encoder.param_groups:
                rate = group["lr"] * (self.gamma if epoch % self.step == 0 else 1.)
                group["lr"] = min(rate, readout.param_groups[0]["lr"])

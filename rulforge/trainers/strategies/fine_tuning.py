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


class Frozen:
    """Freeze the encoder and optimize the downstream regressor.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture.
    """
    def __init__(self, encoder, regressor):
        """See the class documentation for initialization parameters."""
        self.encoder = encoder
        self.regressor = regressor

    def __call__(self, module):
        """Apply the configured policy.

        Parameters
        ----------
        module : torch.nn.Module
            Module whose parameters participate in the operation.
        """
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        return Joint()(self.regressor)


FINE_TUNING = {"joint": Joint, "frozen": Frozen}


class ParameterSelection:
    """Enable selected modules and freeze designated modules.

    Parameters
    ----------
    selected : iterable of torch.nn.Module
        Modules enabled or frozen by the parameter selection policy.
    frozen : iterable of torch.nn.Module
        Modules enabled or frozen by the parameter selection policy. Default is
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


FINE_TUNING["selected"] = ParameterSelection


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

    def start_epoch(self, epoch):
        """Compute start epoch.

        Parameters
        ----------
        epoch : int
            One-based epoch index in the current stage.
        """
        enabled = epoch > self.unfreeze_epoch
        self.encoder.train(enabled)
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(enabled)

    def validate(self, model):
        """Validate.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        """
        self.regressor.eval()


FINE_TUNING["contrastive_readout"] = ReadoutAfterContrastive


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
        """
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        for module, milestone in self.schedule:
            if epoch >= milestone:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)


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
        """
        super().start_epoch(epoch)
        if epoch > self.unfreeze_epoch:
            readout, encoder = self.optimizers
            for group in encoder.param_groups:
                rate = group["lr"] * (self.gamma if epoch % self.step == 0 else 1.)
                group["lr"] = min(rate, readout.param_groups[0]["lr"])


FINE_TUNING.update(progressive=Progressive, scheduled_readout=ScheduledReadout)

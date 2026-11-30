from .joint import Joint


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

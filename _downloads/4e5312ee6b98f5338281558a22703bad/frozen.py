from rulforge.components.representation_learning.fine_tuning.joint import Joint


class Frozen:
    """Freeze the encoder and optimize the downstream regressor.

    Supply both modules to bind a specific encoder and regressor. Otherwise
    the fitted network must expose them as `encoder` and `regressor`.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose parameters are frozen.
    regressor : torch.nn.Module or None
        Regressor whose parameters are optimized.
    """
    def __init__(self, encoder=None, regressor=None):
        if (encoder is None) != (regressor is None):
            raise ValueError("Supply both the frozen encoder and the trainable regressor")
        self.encoder = encoder
        self.regressor = regressor

    def __call__(self, model):
        encoder = model.encoder if self.encoder is None else self.encoder
        regressor = model.regressor if self.regressor is None else self.regressor
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        return Joint()(regressor)

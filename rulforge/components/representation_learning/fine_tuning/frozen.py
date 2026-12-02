from rulforge.components.representation_learning.fine_tuning.parameter_selection import ParameterSelection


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
        """Freeze the encoder and select trainable readout parameters.

        Parameters
        ----------
        model : torch.nn.Module
            Fitted network supplying encoder and regressor when left unbound.

        Returns
        -------
        list of torch.nn.Parameter
            Trainable regressor parameters after the encoder is frozen.
        """
        encoder = model.encoder if self.encoder is None else self.encoder
        regressor = model.regressor if self.regressor is None else self.regressor
        return ParameterSelection((regressor,), (encoder,))(model)

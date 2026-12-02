from torch import nn
from rulforge.components._registry import build_regressor
from rulforge.components.generic.encoder_readout import _EncoderReadout, _window_input
from rulforge.components.generic.rul_model import BaseRULModel


class EncodedRegressor(nn.Sequential, BaseRULModel):
    """Compose an encoder and a head, with optional feature readout stages.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    encoder_name : str
        Registered submodule name used in the checkpoint state dictionary.
        Default is ``'0'``.
    regressor_name : str
        Registered submodule name used in the checkpoint state dictionary.
        Default is ``'1'``.
    projector : str, mapping, torch.nn.Module, sequence or None
        Ordered transformations of raw encoder features. The default
        'original' keeps the encoder's original output; None and an empty
        sequence bypass the readout.
    """
    def __init__(self, encoder, regressor, feature_extractor=None, *,
                 encoder_name="0", regressor_name="1", projector="original"):
        """See the class documentation for initialization parameters."""
        super().__init__()
        encoder = _EncoderReadout._with_encoder_readout(encoder, projector)
        kind = getattr(encoder, "output_kind", None)
        width = getattr(encoder, "output_size", None)
        if projector != "original" or (kind and getattr(regressor, "input_kind", None)):
            regressor = build_regressor(regressor, input_kind=kind, **(
                {"input_dim": width} if width is not None else {}))
        # Some released models store these modules under different checkpoint keys.
        if feature_extractor is not None:
            self.add_module("feature_extractor", feature_extractor)
        self.add_module(encoder_name, encoder)
        self.add_module(regressor_name, regressor)
        self._encoder_name = encoder_name
        self._regressor_name = regressor_name

    def prepare_input(self, x):
        """Apply feature extraction and input preparation.

        Parameters
        ----------
        x : torch.Tensor
            Floating windows of shape (batch, time, channels), or already extracted
            features with the same axis order.

        Returns
        -------
        torch.Tensor
            Prepared input windows with batch first and channels last.
        """
        extractor = self._modules.get("feature_extractor")
        return extractor(x) if extractor is not None else x

    def encode_features(self, x, *, extracted=False):
        """Return features before any output aggregation or projection.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows or extracted features of shape (batch, time, channels).
        extracted : bool
            Skip the feature extractor when the input is already prepared.

        Returns
        -------
        object
            Raw feature representation returned by the underlying encoder.
        """
        if not extracted:
            x = self.prepare_input(x)
        encoder = self._modules[self._encoder_name]
        return getattr(encoder, "encode_features", encoder)(_window_input(encoder, x))

    def forward(self, x, *, extracted=False, return_input=False):
        """Encode windows and apply the configured prediction head.

        Parameters
        ----------
        x : torch.Tensor
            Floating windows of shape (batch, time, channels), or already extracted
            features with the same axis order.
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.
        return_input : bool
            Include the effective input after any feature extraction. Default is
            ``False``.

        Returns
        -------
        torch.Tensor or tuple
            The configured head's predictions with the batch axis first.
            Point heads return (batch,) or (batch, 1). Distributional heads
            can return parameters or a tuple of tensors. If return_input is
            true, the result is paired with the effective input windows.
        """
        if not extracted:
            x = self.prepare_input(x)
        prediction, _ = self.predict_with_representation(x, extracted=True)
        return (prediction, x) if return_input else prediction

    def predict_with_representation(self, x, *, extracted=False):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Floating windows of shape (batch, time, channels), or already extracted
            features with the same axis order.
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.

        Returns
        -------
        tuple
            Prediction and the corresponding readout representation, with the batch
            axis first.
        """
        if not extracted:
            x = self.prepare_input(x)
        latent = self.encode(x, extracted=True)
        return getattr(self, self._regressor_name)(latent), latent

    def encode(self, x, *, extracted=False):
        """Apply the encoder's predictive readout to a sensor window.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows or extracted features of shape (batch, time, channels).
        extracted : bool
            Skip the feature extractor when the input is already prepared.

        Returns
        -------
        object
            Encoder readout passed to the configured prediction head.
        """
        if not extracted:
            x = self.prepare_input(x)
        encoder = self._modules[self._encoder_name]
        return encoder(_window_input(encoder, x))

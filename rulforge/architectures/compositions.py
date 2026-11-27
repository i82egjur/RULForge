"""Compose an encoder and a point readout."""
from torch import nn


class EncodedRegressor(nn.Sequential):
    """Compose a vector encoder and a regression head.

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
    """
    def __init__(self, encoder, regressor, feature_extractor=None, *,
                 encoder_name="0", regressor_name="1"):
        """See the class documentation for initialization parameters."""
        super().__init__()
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
        """
        extractor = self._modules.get("feature_extractor")
        return extractor(x) if extractor is not None else x

    def forward(self, x, *, extracted=False, return_input=False):
        """Encode windows and predict point RUL, optionally returning the prepared
        input.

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
        torch.Tensor or tuple of torch.Tensor
            Point forecasts, or the forecasts and effective input when return_input
            is true.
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
        latent = getattr(self, self._encoder_name)(x)
        return getattr(self, self._regressor_name)(latent), latent


class DiffusionRegressor(nn.Module):
    """Compose a temporal diffusion encoder with a Gaussian RUL head.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    reg_head : torch.nn.Module
        Head exposing location and projected_diffusion methods.
    """
    def __init__(self, encoder, reg_head):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = encoder
        self.reg_head = reg_head
        
    def forward(self, x, horizon=None):
        """Return predictive Gaussian location and scale for the given horizon.

        Parameters
        ----------
        x : torch.Tensor
            Floating raw or prepared windows of shape (batch, time, channels) as
            required by the encoder.
        horizon : torch.Tensor or None
            Time horizon broadcast-compatible with the RUL vector. None uses the
            nonnegative detached point estimate. Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Gaussian RUL locations and positive standard deviations, each of shape
            (batch,).
        """
        return self.predict_with_representation(x, horizon)[0]

    def predict_with_representation(self, x, horizon=None):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Floating raw or prepared windows of shape (batch, time, channels) as
            required by the encoder.
        horizon : torch.Tensor or None
            Time horizon broadcast-compatible with the RUL vector. None uses the
            nonnegative detached point estimate. Default is ``None``.

        Returns
        -------
        tuple
            Pair (mean, std), each (batch,), and latent locations (batch, latent).
        """
        mu, beta = self.encoder(x)

        mean_rul = self.reg_head.location(mu)
        
        if horizon is None:
            horizon = mean_rul.detach().clamp_min(0.0)

        projected_diffusion_sq = self.reg_head.projected_diffusion(beta)

        variance_rul = horizon * projected_diffusion_sq
        std_rul = variance_rul.clamp_min(1e-8).sqrt()

        return (mean_rul, std_rul), mu


class PairEncoder(nn.Module):
    """Encode paired trajectories with a shared encoder.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels).
    channels : int
        Number of signal channels after any feature extraction.
    """
    def __init__(self, encoder, feature_extractor, channels):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = encoder
        self.feature_extractor = feature_extractor
        self.norm = nn.LayerNorm(channels) if feature_extractor is not None else None

    def forward(self, x):
        """Encode the windows with optional feature extraction and normalization.

        Parameters
        ----------
        x : torch.Tensor
            Floating time-major windows (batch, time, channels) passed to a
            channel-first encoder.

        Returns
        -------
        torch.Tensor
            Per-window latent vector of shape (batch, latent_features).
        """
        if self.feature_extractor is not None:
            x = self.norm(self.feature_extractor(x))
        return self.encoder(x.transpose(1, 2).contiguous())

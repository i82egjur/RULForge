"""Contrastive VAE with a recurrent RUL readout.

Notes
-----
**cvae**

The cvae preset uses the reconstruction training plan. The archived reference
to Chen et al. (2024) lacks a resolved citation. The working method has
separately parameterized dense Gaussian branches and frozen GRU fitting. Start
with ordered floating sensor windows (windows, time, channels), grouped by
trajectory. Pretrain the unlabelled branch with reconstruction MSE and Gaussian
KL, transfer its weights to the labelled branch, and fit the GRU head with RMSE
while the transferred encoder is frozen.

The default components are model=cvae_rul, encoder=cvae_features,
decoder=cvae_mlp, regressor=gru. The configured loss slots are
pretraining=variational_mse, pretraining_validation=variational_mse,
supervised=rmse, validation=rmse. Prediction returns a deterministic point
vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.
"""
import torch.nn as nn

from rulforge.architectures.encoders.variational_dense import sample_logvar
from rulforge.architectures.registry import build_decoder, build_encoder, build_regressor, require_output
from rulforge.configs import load_config


class CVAERUL(nn.Module):
    """Learn separate variational representations and fit a GRU RUL readout.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    hidden_dim : int or None
        Width of the GRU readout. None resolves to 50. Default is ``None``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    latent_dim : int or None
        Number of latent coordinates. None resolves to 7. Default is ``None``.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer. None resolves to 10. Default
        is ``None``.
    feature_dim : int or None
        Width of the signal or observation vector. None resolves to 7. Default
        is ``None``.
    dropout : float or None
        Drop probability in [0, 1] for the corresponding layer during training.
        None resolves to 0.5. Default is ``None``.
    decoder_dims : sequence of int or None
        Widths of successive dense layers. None resolves to [20, 28]. Default
        is ``None``.
    """
    def __init__(self, input_size, hidden_dim=None, feature_extractor=None, selections=None,
                 latent_dim=None, encoder_hidden_dim=None, feature_dim=None, dropout=None, decoder_dims=None):
        """Initialize the CVAERUL component.

        Parameters
        ----------
        input_size : int
            Width of each input feature vector.
        hidden_dim : int or None
            Width of the GRU readout. None resolves to 50. Default is ``None``.
        feature_extractor : torch.nn.Module or None
            Optional transform from raw floating windows (batch, time, channels) to
            feature windows (batch, patches, feature_channels). Default is
            ``None``.
        selections : mapping or None
            Architecture specifications keyed by component role. Default is
            ``None``.
        latent_dim : int or None
            Number of latent coordinates. None resolves to 7. Default is ``None``.
        encoder_hidden_dim : int or None
            Width of the corresponding hidden layer. None resolves to 10. Default
            is ``None``.
        feature_dim : int or None
            Width of the signal or observation vector. None resolves to 7. Default
            is ``None``.
        dropout : float or None
            Drop probability in [0, 1] for the corresponding layer during training.
            None resolves to 0.5. Default is ``None``.
        decoder_dims : sequence of int or None
            Widths of successive dense layers. None resolves to [20, 28]. Default
            is ``None``.

        Notes
        -----
        None for an architecture option resolves through the cvae preset.
        hidden_dim describes the GRU state and is read from the preset when
        omitted.
        """
        super().__init__()
        if feature_extractor is not None:
            input_size = feature_extractor.output_channels(input_size)

        options = dict(latent_dim=latent_dim, encoder_hidden_dim=encoder_hidden_dim,
                       feature_dim=feature_dim, dropout=dropout, decoder_dims=decoder_dims)
        if hidden_dim is None or None in options.values():
            preset = load_config("cvae")
            options = {name: preset["architecture"][name] if value is None else value
                       for name, value in options.items()}
            if hidden_dim is None:
                hidden_dim = preset["hidden_dim"]

        decoder_dims = options.pop("decoder_dims")
        selections = selections or {}
        encoder_name = selections.get("encoder", "cvae_features")
        self.encoder_l = build_encoder(encoder_name, input_dim=input_size, defaults=("cvae_features", options))
        require_output(self.encoder_l, "feature_logvar_sequence")
        self.encoder_u = build_encoder(encoder_name, input_dim=input_size, defaults=("cvae_features", options))
        self.decoder = build_decoder(
            selections.get("decoder", "cvae_mlp"), input_kind="sequence",
            latent_dim=self.encoder_u.output_size, output_dim=input_size,
            defaults=("cvae_mlp", dict(decoder_dims=decoder_dims, dropout=options["dropout"])))
        self.feature_extractor = feature_extractor
        self.readout = build_regressor(
            selections.get("regressor", "gru"), input_dim=self.encoder_l.feature_size,
            input_kind="sequence", prediction_kind="point_column", defaults=("gru", dict(hidden_dim=hidden_dim)))
        if not hasattr(self.readout, "with_representation"):
            raise ValueError("CVAE requires a sequence readout exposing its last recurrent state")

    reparameterize = staticmethod(sample_logvar)

    def encode(self, x, labeled=True):
        """Evaluate the labelled or unlabelled encoder on effective features.

        Parameters
        ----------
        x : torch.Tensor
            Prepared floating features of shape (batch, time, feature_channels).
        labeled : bool
            Select the labelled encoder branch when true. Default is ``True``.

        Returns
        -------
        tuple of torch.Tensor
            Latent mean and log variance with shape (batch, time, latent).
        """
        encoder = self.encoder_l if labeled else self.encoder_u
        return encoder(x)

    def reconstruct(self, x, sample, return_target=False):
        """Reconstruct.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        sample : bool
            Enable sampling in the stochastic part of the model.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Reconstruction of shape (batch, time, features), latent mean and log
            variance, and optionally the effective input.
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        mu, logvar = self.encode(x, labeled=False)
        z = self.reparameterize(mu, logvar) if sample else mu
        output = self.decoder(z), mu, logvar
        return (*output, x) if return_target else output

    def forward(self, x, reconstruct=False, sample=True, return_target=False):
        """Run point regression or variational reconstruction.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        reconstruct : bool
            Run the reconstruction branch in place of the RUL readout. Default is
            ``False``.
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        torch.Tensor or tuple
            Point output (batch, 1) in prediction mode, or the tuple described by
            reconstruct in reconstruction mode.
        """
        if reconstruct:
            return self.reconstruct(x, sample, return_target)
        return self.predict_with_representation(x)[0]

    def predict_with_representation(self, x):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        tuple of torch.Tensor
            Point RUL of shape (batch, 1) and the last GRU state of shape (batch,
            hidden).
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        return self.readout.with_representation(self.encoder_l.network(x))

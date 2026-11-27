"""Corrected contrastive VAE with latent-sequence RUL regression.

Notes
-----
**cvae_corrected**

The cvae_corrected preset uses the reconstruction training plan. Changes the
encoder branches, fits a stacked LSTM RUL head and uses MSE. Kept separately
from the GRU variant. Start with ordered floating sensor windows (windows,
time, channels), grouped by trajectory. Learn reconstruction with MSE and
Gaussian KL, transfer encoder weights, and supervise the LSTM readout by MSE.

The default components are model=corrected_cvae, encoder=corrected_cvae,
decoder=corrected_cvae_mlp, regressor=corrected_cvae_lstm. The configured loss
slots are supervised=mse, validation=rmse, pretraining=variational_mse,
pretraining_validation=variational_mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.
"""
import torch.nn as nn

from rulforge.architectures.encoders.variational_dense import sample_logvar
from rulforge.architectures.registry import build_decoder, build_encoder, build_regressor, require_output
from rulforge.configs import load_config


class CorrectedCVAERUL(nn.Module):
    """Learn variational branches and fit a stacked LSTM RUL readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector. Default is ``28``.
    latent_dim : int or None
        Number of latent coordinates. None resolves to 7. Default is ``None``.
    dropout : float or None
        Drop probability in [0, 1] for the corresponding layer during training.
        None resolves to 0.5. Default is ``None``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer. None resolves to 10. Default
        is ``None``.
    decoder_hidden_dim : int or None
        Width of the corresponding hidden layer. None resolves to 20. Default
        is ``None``.
    rul_hidden_dim : int or None
        Width of the corresponding hidden layer. None resolves to 32. Default
        is ``None``.
    rul_dense_dim : int or None
        Width of the corresponding hidden layer. None resolves to 8. Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, input_dim=28, latent_dim=None, dropout=None, feature_extractor=None,
                 encoder_hidden_dim=None, decoder_hidden_dim=None, rul_hidden_dim=None,
                 rul_dense_dim=None, selections=None):
        """Initialize the CorrectedCVAERUL component.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector. Default is ``28``.
        latent_dim : int or None
            Number of latent coordinates. None resolves to 7. Default is ``None``.
        dropout : float or None
            Drop probability in [0, 1] for the corresponding layer during training.
            None resolves to 0.5. Default is ``None``.
        feature_extractor : torch.nn.Module or None
            Optional transform from raw floating windows (batch, time, channels) to
            feature windows (batch, patches, feature_channels). Default is
            ``None``.
        encoder_hidden_dim : int or None
            Width of the corresponding hidden layer. None resolves to 10. Default
            is ``None``.
        decoder_hidden_dim : int or None
            Width of the corresponding hidden layer. None resolves to 20. Default
            is ``None``.
        rul_hidden_dim : int or None
            Width of the corresponding hidden layer. None resolves to 32. Default
            is ``None``.
        rul_dense_dim : int or None
            Width of the corresponding hidden layer. None resolves to 8. Default is
            ``None``.
        selections : mapping or None
            Architecture specifications keyed by component role. Default is
            ``None``.

        Notes
        -----
        None for an architecture option resolves through the cvae_corrected
        preset.
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)

        options = dict(latent_dim=latent_dim, dropout=dropout, encoder_hidden_dim=encoder_hidden_dim,
                       decoder_hidden_dim=decoder_hidden_dim, rul_hidden_dim=rul_hidden_dim,
                       rul_dense_dim=rul_dense_dim)
        if None in options.values():
            preset = load_config("cvae_corrected")["architecture"]
            options = {name: preset[name] if value is None else value for name, value in options.items()}

        selections = selections or {}
        encoder_name = selections.get("encoder", "corrected_cvae")
        dropout = options["dropout"]
        encoder_options = dict(latent_dim=options["latent_dim"], dropout=dropout,
                               hidden_dim=options["encoder_hidden_dim"])
        self.encoder_u = build_encoder(encoder_name, input_dim=input_dim,
                                       defaults=("corrected_cvae", encoder_options))
        require_output(self.encoder_u, "logvar_sequence")
        self.encoder_l = build_encoder(encoder_name, input_dim=input_dim,
                                       defaults=("corrected_cvae", encoder_options))

        width = self.encoder_u.output_size
        self.decoder = build_decoder(selections.get("decoder", "corrected_cvae_mlp"), input_kind="sequence",
                                     latent_dim=width, output_dim=input_dim,
                                     defaults=("corrected_cvae_mlp",
                                               dict(dropout=dropout, hidden_dim=options["decoder_hidden_dim"])))
        self.regressor = build_regressor(
            selections.get("regressor", "corrected_cvae_lstm"), input_dim=width,
            input_kind="sequence", prediction_kind="point_column",
            defaults=("corrected_cvae_lstm", dict(dropout=dropout, hidden_dim=options["rul_hidden_dim"],
                                                 dense_dim=options["rul_dense_dim"])))

    reparameterize = staticmethod(sample_logvar)

    def encode(self, x, branch="u"):
        """Evaluate the selected Gaussian encoder branch.

        Parameters
        ----------
        x : torch.Tensor
            Prepared floating features of shape (batch, time, feature_channels).
        branch : {'l', 'u'}
            Select the labelled or unlabelled variational branch. Default is
            ``'u'``.

        Returns
        -------
        tuple of torch.Tensor
            Latent mean and log variance of shape (batch, time, latent).
        """
        if branch == "u":
            return self.encoder_u(x)
        elif branch == "l":
            return self.encoder_l(x)
        else:
            raise ValueError("branch must be 'u' or 'l'")

    def forward_vae(self, x, branch="u", sample=True, return_target=False):
        """Reconstruct a window from the selected variational branch.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        branch : {'l', 'u'}
            Select the labelled or unlabelled variational branch. Default is
            ``'u'``.
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Reconstruction, latent mean, latent log variance, and optionally the
            effective input tensor.
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        mu, logvar = self.encode(x, branch)

        if sample:
            z = self.reparameterize(mu, logvar)
        else:
            z = mu

        reconstruction = self.decoder(z)

        return (reconstruction, mu, logvar, x) if return_target else (reconstruction, mu, logvar)

    def forward(self, x, branch="l"):
        """Predict RUL from the selected variational branch.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        branch : {'l', 'u'}
            Select the labelled or unlabelled variational branch. Default is
            ``'l'``.

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch, 1).
        """
        return self.predict_with_representation(x, branch)[0]


    def predict_with_representation(self, x, branch="l"):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        branch : {'l', 'u'}
            Select the labelled or unlabelled variational branch. Default is
            ``'l'``.

        Returns
        -------
        tuple of torch.Tensor
            Point RUL of shape (batch, 1) and the final latent location of shape
            (batch, latent).
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        latent, _ = self.encode(x, branch)
        return self.regressor(latent), latent[:, -1]



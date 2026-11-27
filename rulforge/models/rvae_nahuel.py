"""Sample from a masked recurrent latent and predict RUL.

Notes
-----
**rvae_nahuel**

The rvae_nahuel preset uses the supervised training plan. Native Torch port of
the archived Keras model. The preset uses a latent-KL-plus-RUL objective
without a reconstruction stage, and uses the repository benchmark datasets.
Start with ordered floating sensor windows (windows, time, channels), grouped
by trajectory. Fit a point squared-error term on a latent draw with standard
Gaussian KL on the encoder moments. Prediction draws multiple independent
reparameterized latents.

The default components are model=nahuel_rvae, encoder=masked_variational_lstm,
regressor=dense_column. The configured loss slots are
supervised=variational_mse, validation=variational_mse. Prediction returns
empirical RUL draws (draws, observations) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Costa and Sánchez, Remaining Useful Life Estimation Using a Recurrent
Variational Autoencoder. https://portalinvestigacion.uniovi.es/documentos/6173e
3ad1c8ff27873b91df5?lang=es

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("rvae_nahuel", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
import torch
from torch import nn

from rulforge.architectures.registry import build_encoder, build_regressor, require_output


class NahuelRVAE(nn.Module):
    """Predict RUL draws from a masked variational recurrent encoder.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``300``.
    latent_dim : int
        Number of latent coordinates. Default is ``2``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    readout_hidden_dim : int or None
        Width of the corresponding hidden layer. Default is ``200``.
    """
    def __init__(self, input_dim, hidden_dim=300, latent_dim=2, feature_extractor=None,
                 selections=None, readout_hidden_dim=200):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        channels = (feature_extractor.output_channels(input_dim)
                    if feature_extractor is not None else input_dim)
        selections = selections or {}
        self.encoder = build_encoder(
            selections.get("encoder", "masked_variational_lstm"), input_dim=channels, initialize=False,
            defaults=("masked_variational_lstm", dict(hidden_dim=hidden_dim, latent_dim=latent_dim)))
        require_output(self.encoder, "logvar_vector")
        self.regressor = build_regressor(
            selections.get("regressor", "dense_column"), input_dim=self.encoder.output_size,
            input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(readout_hidden_dim,), activation="tanh")))
        self.encoder.initialize_weights()
        for layer in self.regressor.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    @property
    def lstm(self):
        """Return the LSTM used by the variational encoder."""
        return self.encoder.lstm

    @property
    def mean(self):
        """Return the affine latent location head."""
        return self.encoder.mean

    @property
    def logvar(self):
        """Return the affine latent log-variance head."""
        return self.encoder.logvar

    def forward(self, inputs, n_samples=1, return_latent=False, noise=None):
        """Read RUL from sampled latent states.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``1``.
        return_latent : bool
            Include latent coordinates with the main output. Default is ``False``.
        noise : torch.Tensor or None
            Optional standard-normal noise of shape (draws, batch, latent) and
            matching dtype and device. Default is ``None``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            RUL predictions of shape (draws, batch, 1) with the draw axis removed
            when n_samples=1. Include mean and log variance (batch, latent) when
            requested.
        """
        if self.feature_extractor is not None:
            inputs = self.feature_extractor(inputs)
        mean, logvar = self.encoder(inputs)
        if noise is None:
            noise = torch.randn(n_samples, mean.size(0), mean.size(1),
                                device=mean.device, dtype=mean.dtype)
        latent = mean + (0.5 * logvar).exp() * noise
        prediction = self.regressor(latent)
        if n_samples == 1:
            prediction = prediction.squeeze(0)
        return (prediction, mean, logvar) if return_latent else prediction

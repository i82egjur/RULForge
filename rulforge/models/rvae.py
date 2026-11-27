"""Recurrent variational reconstruction and empirical RUL prediction.

Notes
-----
**rvae**

The rvae preset uses the reconstruction training plan. Uses sampled Gaussian
latent trajectories, sensor reconstruction and empirical CRPS RUL fitting.
Exact protocol attribution is unresolved. Start with ordered floating sensor
windows (windows, time, channels), grouped by trajectory. Jointly minimize
empirical CRPS on observed RULs, reconstruction MSE and a weighted Gaussian KL
estimated from the latent draws.

The default components are encoder=gaussian_lstm, decoder=recurrent,
regressor=affine. The configured loss slots are supervised=empirical_crps,
validation=sampled_rmse, reconstruction=mse, kl=sampled_kl. Prediction returns
empirical RUL draws (draws, observations) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

Base preset options

* ``reconstruction_weight`` (float, default 0.25)
  Weight of the sensor reconstruction loss.
* ``training_draws`` (int, default 30)
  Positive count of latent draws for training.
* ``inference.draws`` (int, default 30)
  Positive count of predictive draws.
* ``checkpoint_warmup`` (int, default 10)
  Number of warmup epochs in the checkpoint policy.
* ``kl_epsilon`` (float, default 1e-06)
  Variance stabilization for the empirical latent KL.
"""
import torch
import torch.nn as nn


class RecurrentVAE(nn.Module):
    """Reconstruct windows and predict RUL draws using Gaussian recurrent
    latents.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    decoder : torch.nn.Module
        Decoder whose latent input geometry matches the encoder.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture. Default is ``None``.
    calibrator : callable or None
        Optional transformation applied to normalized RUL draws. Default is
        ``None``.
    """
    def __init__(self, encoder, decoder, regressor=None, calibrator=None):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.regressor = regressor
        self.calibrator = calibrator

    def sample_z(self, mu, sigma, n_samples=30):
        """Draw reparameterized samples from the diagonal Gaussian.

        Parameters
        ----------
        mu : torch.Tensor
            Floating location of shape (batch, latent).
        sigma : torch.Tensor
            Floating positive standard deviation of shape (batch, latent).
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``30``.

        Returns
        -------
        torch.Tensor
            Reparameterized latent draws of shape (draws, batch, latent).
        """
        eps = torch.randn(
            n_samples, mu.size(0), mu.size(1),
            device=mu.device,
            dtype=mu.dtype
        )
        return mu.unsqueeze(0) + eps * sigma.unsqueeze(0)

    def reconstruct(self, x, sample=True):
        """Reconstruct.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        tuple of torch.Tensor
            Reconstructed sequence (batch, time, features), latent mean and latent
            standard deviation (batch, latent).
        """
        mu, sigma = self.encoder(x)

        if sample:
            eps = torch.randn_like(mu)
            z = mu + sigma * eps
        else:
            z = mu

        x_recon = self.decoder(z)

        return x_recon, mu, sigma

    def predict_samples(self, x, n_samples=30, calibrated=True, return_target=False):
        """Draw Monte Carlo RUL predictions and their latent states.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``30``.
        calibrated : bool
            Apply the model's calibration callable if one is present. Default is
            ``True``.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            RUL draws (draws, batch), latent draws (draws, batch, latent), and
            optionally the effective input (batch, time, features).
        """
        mu, sigma, target = self.encoder(x, return_target=True)

        z_samples = self.sample_z(mu, sigma, n_samples)
        y_samples = self.regressor(z_samples).squeeze(-1)

        if calibrated and self.calibrator is not None:
            y_samples = self.calibrator(y_samples)

        return (y_samples, z_samples, target) if return_target else (y_samples, z_samples)

    def predict_rul(self, x, max_rul=1.0,
                    n_samples=30, monte_carlo=False):

        # # Propagación analítica exacta para el regresor afín
        # if not monte_carlo and self.calibrator is None:
        #     mu, sigma = self.encoder(x)

        #     y_mean, y_std = (
        #         self.regressor.distribution_parameters(mu, sigma)
        #     )

        # else:
        #     if n_samples < 2:
        #         raise ValueError("n_samples debe ser >= 2")

        """Draw normalized RUL and recurrent latent samples.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        max_rul : float
            Legacy argument retained for call compatibility. This method always
            returns normalized samples. Default is ``1.0``.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``30``.
        monte_carlo : bool
            Legacy argument retained for call compatibility. This method always
            returns normalized samples. Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            RUL draws (draws, batch) and latent draws (draws, batch, latent).
        """
        y_samples, z_samples = self.predict_samples(
            x,
            n_samples=n_samples,
            calibrated=True
        )

        # y_mean = y_samples.mean(dim=0)
        # y_std = y_samples.std(dim=0, unbiased=False)

        # y_std = y_std.clamp(min=1e-6)

        return y_samples, z_samples

    def forward(self, x, samples=False, max_rul=1.0, n_samples=30, return_target=False):
        """Draw normalized RUL and recurrent latent samples.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        samples : bool
            Legacy argument retained for call compatibility. This method always
            returns normalized samples. Default is ``False``.
        max_rul : float
            Legacy argument retained for call compatibility. This method always
            returns normalized samples. Default is ``1.0``.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``30``.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Predictive and latent draws as in predict_samples, plus the effective
            input when requested.
        """
        return self.predict_samples(x, n_samples=n_samples, return_target=return_target)

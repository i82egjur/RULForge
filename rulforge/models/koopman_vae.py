"""Stochastic Koopman observables and sampled RUL regression.

Notes
-----
**koopman_vae**

The koopman_vae preset uses the dynamics training plan. Gaussian recurrent
latents, Koopman evolution and a sampled RUL readout. Exact attribution for
this combination is unresolved. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Window pairs or tuplets
retain the trajectory identity and temporal or label gaps used by the
objective. Jointly fit empirical CRPS on observed RULs, latent KL and a
weighted latent consistency term using consecutive windows. Scores average over
samples on the draw axis.

The default components are encoder=gaussian_lstm, regressor=koopman_mlp,
projection=koopman_projection, operator=koopman_operator. The configured loss
slots are supervised=empirical_crps, validation=sampled_rmse,
consistency=koopman_consistency, kl=standard_kl_scale. Prediction returns
empirical RUL draws (draws, observations) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

Base preset options

* ``koopman_weight`` (float, default 0.05)
  Weight of the latent consistency objective.
* ``kl_weight`` (float, default 0.001)
  Weight of the Gaussian latent KL.
"""
import torch
import torch.nn as nn

from rulforge.architectures.registry import build_auxiliary


from rulforge.architectures.regressors.dense import koopman_mlp as RegressorHead


class TFKVAE(nn.Module):
    """Predict sampled RUL from stochastic Koopman observable trajectories.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture. Default is ``None``.
    latent_dim : int
        Number of latent coordinates. Default is ``32``.
    koopman_dim : int
        Number of Koopman observable coordinates. Default is ``32``.
    calibrator : callable or None
        Optional transformation applied to normalized RUL draws. Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(
        self,
        encoder,
        regressor=None,
        latent_dim=32,
        koopman_dim=32,
        calibrator=None,
        selections=None,
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.encoder = encoder

        selections = selections or {}
        self.projection = build_auxiliary(selections.get("projection", "koopman_projection"),
                                          contract="koopman_projection", latent_dim=latent_dim,
                                          koopman_dim=koopman_dim)
        self.koopman = build_auxiliary(selections.get("operator", "koopman_operator"),
                                       contract="koopman_operator", latent_dim=koopman_dim)

        self.regressor = (
            regressor
            if regressor is not None
            else RegressorHead(prev=koopman_dim)
        )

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
            Projected draws of shape (draws, batch, koopman_dim).
        """
        eps = torch.randn(
            n_samples,
            mu.size(0),
            mu.size(1),
            device=mu.device,
            dtype=mu.dtype
        )

        y_samples = (
            mu.unsqueeze(0)
            + eps * sigma.unsqueeze(0)
        )

        return self.projection(y_samples)

    def encode(self, x, sample=True):

        """Collect the latent representation.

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
            Projected draw and projected location of shape (batch, koopman_dim),
            then Gaussian mean and standard deviation (batch, latent).
        """
        mu, sigma = self.encoder(x)

        # Coordenada determinista
        z_mean = self.projection(mu)

        if sample:
            eps = torch.randn_like(sigma)
            y = mu + sigma * eps
            z = self.projection(y)
        else:
            z = z_mean

        return z, z_mean, mu, sigma

    def forward_pair(self, xi, xj, n_samples=30):

        """Estimate the latent dynamics and RUL for a pair of windows.

        Parameters
        ----------
        xi : torch.Tensor
            Floating paired windows of shape (batch, time, channels), earlier or
            later respectively.
        xj : torch.Tensor
            Floating paired windows of shape (batch, time, channels), earlier or
            later respectively.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``30``.

        Returns
        -------
        dict
            RUL draws yi_pred (draws, batch), Koopman observables and forecasts
            (batch, koopman_dim), and Gaussian locations and standard deviations
            (batch, latent).
        """
        batch_size = xi.size(0)

        # Unificar ambos instantes
        x = torch.cat([xi, xj], dim=0)

        # Una única llamada al encoder
        mu, sigma = self.encoder(x)


        eps = torch.randn_like(sigma)
        y = mu + sigma * eps

        z = self.projection(y)
        z_mean = self.projection(mu)

        # Recuperar ambos instantes
        zi, zj = z.split(batch_size, dim=0)
        
        zi_mean, zj_mean = z_mean.split(batch_size, dim=0)

        mu_i, mu_j = mu.split(batch_size, dim=0)
        sigma_i, sigma_j = sigma.split(batch_size, dim=0)

        # Koopman
        zj_pred = self.koopman(zi)
        zj_mean_pred = self.koopman(zi_mean)

        z_samples = self.sample_z(
            mu_i, sigma_i, n_samples=n_samples
        )
        y_samples = self.regressor(
            z_samples
        ).squeeze(-1)

        return {
            "yi_pred": y_samples,
            "zi": zi,
            "zj": zj,
            "zj_pred": zj_pred,
            "zi_mean": zi_mean,
            "zj_mean": zj_mean,
            "zj_mean_pred": zj_mean_pred,
            "mu_i": mu_i,
            "sigma_i": sigma_i,
            "mu_j": mu_j,
            "sigma_j": sigma_j,
        }

    def predict_samples(self, x, n_samples=30,
                        calibrated=True):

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

        Returns
        -------
        tuple of torch.Tensor
            Normalized RUL draws (draws, batch) and projected draws (draws, batch,
            koopman_dim).
        """
        mu, sigma = self.encoder(x)

        z_samples = self.sample_z(
            mu, sigma, n_samples
        )

        y_samples = self.regressor(
            z_samples
        ).squeeze(-1)

        if calibrated and self.calibrator is not None:
            y_samples = self.calibrator(y_samples)

        return y_samples, z_samples

    def predict_rul(
        self,
        x,
        max_rul=1.0,
        n_samples=30,
        monte_carlo=False
    ):

        """Draw normalized RUL and Koopman latent samples.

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
            RUL draws (draws, batch) and Koopman draws (draws, batch, koopman_dim).
        """
        return self.predict_samples(
            x,
            n_samples=n_samples,
            calibrated=True
        )

    def forward(
        self,
        x,
        samples=False,
        max_rul=1.0,
        n_samples=30
    ):

        """Draw normalized RUL and Koopman observable samples.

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

        Returns
        -------
        tuple of torch.Tensor
            RUL draws (draws, batch) and Koopman draws (draws, batch, koopman_dim).
        """
        return self.predict_rul(
            x,
            max_rul=max_rul,
            n_samples=n_samples,
            monte_carlo=samples
        )

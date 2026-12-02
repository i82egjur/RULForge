import torch
import torch.nn as nn
from rulforge.components.representation_learning.generative.recurrent.recurrent_network import (
    gaussian_latent_draws,
    read_latent_draws,
)
from rulforge.components.generic.encoder_readout import _check_gaussian_output, _window_input
from rulforge.components._registry import build_auxiliary, build_regressor


class _KoopmanVAENetwork(nn.Module):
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
        feature_extractor=None,
        observable_projector="original",
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.encoder = encoder
        self.feature_extractor = feature_extractor

        selections = selections or {}
        self.projection = (build_auxiliary(selections.get("projection", "koopman_projection"),
                                           contract="koopman_projection", latent_dim=latent_dim,
                                           koopman_dim=koopman_dim)
                           if observable_projector == "original" else observable_projector)
        self.koopman = build_auxiliary(selections.get("operator", "koopman_operator"),
                                       contract="koopman_operator", latent_dim=koopman_dim)

        self.regressor = (
            regressor
            if regressor is not None
            else build_regressor("tanh_mlp", input_dim=koopman_dim)
        )

        self.calibrator = calibrator

    def _moments(self, x):
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        return _check_gaussian_output(self.encoder, self.encoder(_window_input(self.encoder, x)),
                                      (x.size(0), self.encoder.output_size))

    def _observables(self, latents):
        if latents.dim() > 2 and hasattr(self.projection, "stages"):
            projected = self.projection(latents.reshape(-1, latents.size(-1)))
            return projected.reshape(*latents.shape[:-1], self.projection.output_size)
        return self.projection(latents)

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
        return self._observables(gaussian_latent_draws(mu, sigma, n_samples))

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
        mu, sigma = self._moments(x)

        # Coordenada determinista
        z_mean = self._observables(mu)

        if sample:
            eps = torch.randn_like(sigma)
            y = mu + sigma * eps
            z = self._observables(y)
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
        mu, sigma = self._moments(x)


        eps = torch.randn_like(sigma)
        y = mu + sigma * eps

        z = self._observables(y)
        z_mean = self._observables(mu)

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
        y_samples = read_latent_draws(self.regressor, z_samples)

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
        mu, sigma = self._moments(x)

        z_samples = self.sample_z(
            mu, sigma, n_samples
        )

        y_samples = read_latent_draws(self.regressor, z_samples, self.calibrator if calibrated else None)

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

from inspect import signature

import torch
import torch.nn as nn
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components._registry import build_decoder, build_regressor, require_output
from rulforge.components.generic.encoder_readout import (
    _check_gaussian_output,
    _window_input,
    _with_encoder_readout,
)


class RecurrentVAE(nn.Module):
    """Predict RUL draws from recurrent Gaussian latents.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    decoder : torch.nn.Module or None
        A reconstruction decoder for a location-and-scale encoder. Pass None
        for the variational readout with a location-and-log-variance encoder.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture. Default is ``None``.
    calibrator : callable or None
        Optional transformation applied to the joint profile's normalized RUL draws.
    feature_extractor : torch.nn.Module or None
        Optional input transform for the variational readout. The joint profile
        applies its input transform inside the encoder.
    """
    def __init__(self, encoder, decoder=None, regressor=None, calibrator=None, *,
                 feature_extractor=None, projector="original"):
        super().__init__()

        self.feature_extractor = feature_extractor
        self.encoder = _with_encoder_readout(encoder, projector)
        if self.encoder is not encoder:
            require_output(self.encoder, "logvar_vector" if decoder is None else "normal")
            if decoder is not None:
                decoder = build_decoder(decoder, input_kind="vector", latent_dim=self.encoder.output_size)
            if regressor is not None:
                regressor = build_regressor(regressor, input_kind="vector", input_dim=self.encoder.output_size,
                                            prediction_kind="point_column")
        self.decoder = decoder
        self.regressor = regressor
        self.calibrator = calibrator
        self._encoder_returns_target = decoder is not None and "return_target" in signature(self.encoder.forward).parameters

    @property
    def lstm(self):
        """Return the variational readout's LSTM."""
        return getattr(self.encoder, "backbone", self.encoder).lstm

    @property
    def mean(self):
        """Return the variational readout's latent location head."""
        projector = getattr(self.encoder, "projector", None)
        if isinstance(projector, ProjectorPipeline):
            projector = projector.stages[-1]
        return projector.location if projector is not None else self.encoder.mean

    @property
    def logvar(self):
        """Return the variational readout's latent log-variance head."""
        projector = getattr(self.encoder, "projector", None)
        if isinstance(projector, ProjectorPipeline):
            projector = projector.stages[-1]
        return projector.dispersion if projector is not None else self.encoder.logvar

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
        return RecurrentVAE.gaussian_latent_draws(mu, sigma, n_samples)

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
        if self.decoder is None:
            raise ValueError("Sensor reconstruction requires an RVAE decoder")
        (mu, sigma), target = self._encode_window(x)

        if sample:
            eps = torch.randn_like(mu)
            z = mu + sigma * eps
        else:
            z = mu

        x_recon = self.decode(z, target)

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
        if self.decoder is None:
            prediction, latent, _, _, target = self._readout_draws(x, n_samples)
            prediction = prediction.squeeze(-1)
        else:
            (mu, sigma), target = self._encode_window(x)
            latent = self.sample_z(mu, sigma, n_samples)
            prediction = RecurrentVAE.read_latent_draws(self.regressor, latent, self.calibrator if calibrated else None)

        return (prediction, latent, target) if return_target else (prediction, latent)

    def _readout_draws(self, x, n_samples, noise=None):
        (mean, logvar), x = self._encode_window(x)
        latent = RecurrentVAE.gaussian_latent_draws(mean, (0.5 * logvar).exp(), n_samples, noise)
        return self.read_latent_draws(self.regressor, latent).unsqueeze(-1), latent, mean, logvar, x

    def _encode_window(self, x):
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        if self._encoder_returns_target:
            *moments, x = self.encoder(_window_input(self.encoder, x), return_target=True)
        else:
            moments = self.encoder(_window_input(self.encoder, x))
        return _check_gaussian_output(self.encoder, moments, (x.size(0), self.encoder.output_size)), x

    def decode(self, latent, target):
        """Decode one draw and require the effective sensor-window shape."""
        result = self.decoder(latent)
        if not torch.is_tensor(result) or result.shape != target.shape:
            raise ValueError("Decoder {} must reconstruct effective sensor windows of shape {}; received {}".format(
                type(self.decoder).__name__, tuple(target.shape), ProjectorPipeline._shape(result)))
        return result

    def _forward_readout(self, inputs, n_samples=1, return_latent=False, noise=None):
        prediction, _, mean, logvar, _ = self._readout_draws(inputs, n_samples, noise)
        if n_samples == 1:
            prediction = prediction.squeeze(0)
        return (prediction, mean, logvar) if return_latent else prediction

    def predict_rul(self, x, max_rul=1.0, n_samples=30, monte_carlo=False):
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
        return self.predict_samples(x, n_samples=n_samples, calibrated=True)

    def _forward_reconstruction(self, x, samples=False, max_rul=1.0, n_samples=30, return_target=False):
        return self.predict_samples(x, n_samples=n_samples, return_target=return_target)

    def forward(self, *args, **kwargs):
        """Use the configured profile's historical prediction contract.

        With a decoder, returns normalized RUL draws and latent draws, plus
        the prepared input when ``return_target=True``. Without a decoder,
        returns RUL columns and, with ``return_latent=True``, Gaussian mean
        and log variance. The latter removes the draw axis for one draw and
        accepts explicit standard-normal ``noise``.
        """
        if self.decoder is None:
            return self._forward_readout(*args, **kwargs)
        return self._forward_reconstruction(*args, **kwargs)

    @staticmethod
    def gaussian_latent_draws(mean, scale, n_samples, noise=None):
        """Draw a batch of diagonal Gaussian latent vectors."""
        if noise is None:
            noise = torch.randn(n_samples, *mean.shape, device=mean.device, dtype=mean.dtype)
        return mean.unsqueeze(0) + noise * scale.unsqueeze(0)

    @staticmethod
    def read_latent_draws(regressor, draws, calibrator=None):
        """Read out normalized RUL for every latent draw."""
        flat = draws.reshape(-1, draws.size(-1))
        values = regressor(flat)
        if getattr(values, "shape", None) != (flat.size(0), 1):
            raise ValueError("Regressor {} must produce a point column for sampled latent regression; received {}".format(
                type(regressor).__name__, ProjectorPipeline._shape(values)))
        predictions = values.reshape(draws.shape[:-1])
        return calibrator(predictions) if calibrator is not None else predictions


gaussian_latent_draws = RecurrentVAE.gaussian_latent_draws
read_latent_draws = RecurrentVAE.read_latent_draws

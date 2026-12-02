"""Temporal diffusion predictor and its Gaussian RUL readout."""
from torch import nn

from rulforge.components._registry import build_regressor, require_output
from rulforge.components.generic.encoder_readout import _with_encoder_readout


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
    def __init__(self, encoder, reg_head, *, projector="original"):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = _with_encoder_readout(encoder, projector)
        if self.encoder is not encoder:
            require_output(self.encoder, "diffusion")
            reg_head = build_regressor(reg_head, input_kind="diffusion", prediction_kind="normal",
                                       input_dim=self.encoder.output_size)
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

from rulforge.components.direct_regression.variational.bayesian_head import BayesianHead
import torch
from torch import nn
from rulforge.components.generic.projectors import Flatten, ProjectorPipeline
from rulforge.components.generic.encoder_readout import _select_projector
from rulforge.components._registry import build_encoder, build_regressor, require_output


class BayesianRUL(nn.Module):
    """Bayesian LSTM and Flipout readout for conditional Gaussian RUL prediction.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    seq_len : int
        Number of time steps expected per sequence.
    hidden_dim : int
        Width of the hidden representation. Default is ``32``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    dense_size1 : int or None
        Width of the corresponding hidden layer. Default is ``32``.
    dense_size2 : int or None
        Width of the corresponding hidden layer. Default is ``16``.
    min_std : float
        Positive standard deviation floor for the predictive head. Default is
        ``0.0001``.
    flipout : mapping or None
        Options forwarded to the Flipout affine layers. Default is ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """

    def __init__(self, input_dim, seq_len,
                 hidden_dim=32, feature_extractor=None, dense_size1=32, dense_size2=16,
                 min_std=1e-4, flipout=None, selections=None, *, projector="original"):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.feature_extractor = feature_extractor
        input_dim = input_dim
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.fd = feature_extractor is not None
        if self.fd:
            seq_len = feature_extractor.output_length(seq_len)
        self.norm = nn.LayerNorm(input_dim)


        selections = selections or {}
        self.encoder = build_encoder(
            selections.get("encoder", "bayesian_lstm"), input_dim=input_dim,
            defaults=("bayesian_lstm", dict(hidden_dim=hidden_dim, flipout=flipout)))
        require_output(self.encoder, "sampled_sequence")
        projector = _select_projector(selections, projector)
        if projector == "original":
            projector = Flatten(output_size=self.encoder.output_size * seq_len)
        self.projector = ProjectorPipeline(projector, input_kind="sampled_sequence",
                                           input_size=self.encoder.output_size,
                                           source=type(self.encoder).__name__)
        if self.projector.output_kind != "vector":
            raise ValueError("BayesianRUL requires a vector to predict Gaussian RUL parameters")
        self.regressor = build_regressor(
            selections.get("regressor", "bayesian_mlp"), input_dim=self.projector.output_size,
            input_kind="vector", prediction_kind="normal_column",
            defaults=("bayesian_mlp", dict(dense_size1=dense_size1, dense_size2=dense_size2,
                                           min_std=min_std, flipout=flipout)))

        if not callable(getattr(self.encoder, "kl_loss", None)):
            raise ValueError("The Flipout backbone must provide sampled recurrent gates and kl_loss()")
        if not callable(getattr(self.regressor, "kl_loss", None)):
            raise ValueError("The recurrent Flipout regressor must support sampling and kl_loss()")

    def forward(self, x, sample=True, *, n_samples=None, return_latent=False):
        """Predict conditional Gaussian parameters under one or more weight draws.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.
            Default is ``None``.
        return_latent : bool
            Include latent coordinates with the main output. Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Gaussian location and positive standard deviation, each (batch, 1).
            Include flattened latent features if requested. n_samples prepends a
            draw axis to every output.
        """
        if self.fd:
            x = self.feature_extractor(x)

            # normaliza por la última dimensión (features)
            x = self.norm(x)

        if n_samples is not None:
            if n_samples < 1:
                raise ValueError("n_samples must be positive")
            components = [self._predict(x, sample, return_latent) for _ in range(n_samples)]
            return tuple(torch.stack(values) for values in zip(*components))
        return self._predict(x, sample, return_latent)

    def predict_components(self, x, n_samples):
        """Return equally weighted predictive mixture components and their latents.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        n_samples : int or None
            Number of Monte Carlo draws. Use a positive count when sampling.

        Returns
        -------
        tuple of torch.Tensor
            Locations and standard deviations (draws, batch, 1) and latent features
            (draws, batch, features).
        """
        return self(x, sample=True, n_samples=n_samples, return_latent=True)

    def _predict(self, x, sample, return_latent=False):
        sequence = self.encoder(x, sample)
        latent = self.projector(sequence)
        mean, std = self.regressor(latent, sample)
        return (mean, std, latent) if return_latent else (mean, std)

    def kl_loss(self):
        # Retain the original order of additions for numerical parity.
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        if isinstance(self.regressor, BayesianHead):
            return (self.encoder.kl_loss() + self.regressor.fc1.kl_loss()
                    + self.regressor.fc2.kl_loss() + self.regressor.fc_out.kl_loss())
        return self.encoder.kl_loss() + self.regressor.kl_loss()

"""Flipout LSTM layers and Bayesian Gaussian RUL regression.

Notes
-----
**bayesian_lstm**

The bayesian_lstm preset uses the supervised training plan. Flipout recurrent
weights and a conditional Gaussian head implement the epistemic and aleatoric
mechanism. Current evaluation uses predictive Gaussian mixtures and the
benchmark schedule. Start with ordered floating sensor windows (windows, time,
channels), grouped by trajectory. Fit the recurrent encoder and dense Flipout
head with Gaussian negative log likelihood plus weighted parameter KL. At
inference, each posterior weight draw supplies its own conditional Gaussian.

The default components are model=bayesian_rul, encoder=bayesian_lstm,
regressor=bayesian_mlp. The configured loss slots are
supervised=bayesian_gaussian, validation=rmse. Prediction returns equally
weighted Gaussian location and standard deviation arrays (components,
observations) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.

References
----------
A probabilistic Bayesian recurrent neural network for remaining useful life
prognostics considering epistemic and aleatory uncertainties (2021).
https://doi.org/10.1002/stc.2811

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("bayesian_lstm", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
import torch
import torch.nn as nn



from rulforge.architectures.components.flipout import LinearFlipout
from rulforge.architectures.registry import build_encoder, build_regressor, require_output


class BayesianLSTMCell(nn.Module):
    """LSTM cell with Flipout affine transforms for the four gates.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    **flipout : mapping or None
        Options forwarded to the Flipout affine layers.
    """

    def __init__(self, input_dim, hidden_dim, **flipout):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.hidden_dim = hidden_dim

        self.input_linear = LinearFlipout(
            input_dim, 4 * hidden_dim, **flipout
        )

        self.hidden_linear = LinearFlipout(
            hidden_dim, 4 * hidden_dim, **flipout
        )

    def forward(self, x, state, sample=True):
        """Advance the recurrent hidden and cell states by one time step.

        Parameters
        ----------
        x : torch.Tensor
            Current floating input of shape (batch, input_dim).
        state : tuple of torch.Tensor
            Current hidden and cell states, each of shape (batch, hidden_dim).
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        tuple of torch.Tensor
            Next hidden and cell states, each (batch, hidden).
        """
        h, c = state

        gates = (
            self.input_linear(x, sample)
            + self.hidden_linear(h, sample)
        )

        i, f, g, o = gates.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return h, c

    def kl_loss(self):
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        return (
            self.input_linear.kl_loss()
            + self.hidden_linear.kl_loss()
        )


class BayesianLSTM(nn.Module):

    """Run a Flipout LSTM across all time steps.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``32``.
    flipout : mapping or None
        Options forwarded to the Flipout affine layers. Default is ``None``.
    **legacy_flipout : dict
        Keyword options passed through to the component or operation.
    """
    def __init__(self, input_dim, hidden_dim=32, flipout=None, **legacy_flipout):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.hidden_dim = hidden_dim
        self.output_size = hidden_dim
        flipout = dict(flipout or {}, **legacy_flipout)
        self.cell = BayesianLSTMCell(
            input_dim, hidden_dim, **flipout
        )

    def forward(self, x, sample=True):
        """Unroll the Flipout cell over the input sequence.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        torch.Tensor
            Hidden state sequence of shape (batch, time, hidden).
        """
        batch_size, seq_len, _ = x.size()

        h = x.new_zeros(batch_size, self.hidden_dim)
        c = x.new_zeros(batch_size, self.hidden_dim)

        outputs = []

        for t in range(seq_len):
            h, c = self.cell(
                x[:, t, :], (h, c), sample
            )
            outputs.append(h.unsqueeze(1))

        return torch.cat(outputs, dim=1)

    def kl_loss(self):
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        return self.cell.kl_loss()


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
                 hidden_dim=32, feature_extractor=None, dense_size1=32, dense_size2=16, min_std=1e-4, flipout=None, selections=None):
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
        self.regressor = build_regressor(
            selections.get("regressor", "bayesian_mlp"), input_dim=self.encoder.output_size * seq_len,
            input_kind="vector", prediction_kind="normal_column",
            defaults=("bayesian_mlp", dict(dense_size1=dense_size1, dense_size2=dense_size2,
                                           min_std=min_std, flipout=flipout)))

    def forward(self, x, sample=True, return_sample=False, n_samples=None, return_latent=False):
        """Predict conditional Gaussian parameters under one or more weight draws.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.
        return_sample : bool
            Legacy flag retained for compatibility. Use n_samples to request
            stacked Gaussian components. Default is ``False``.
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
        latent = sequence.contiguous().view(sequence.size(0), -1)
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
        return (self.encoder.kl_loss() + self.regressor.fc1.kl_loss()
                + self.regressor.fc2.kl_loss() + self.regressor.fc_out.kl_loss())

"""Conditioned Koopman degradation dynamics and a latent RUL readout.

Notes
-----
**koopman**

The koopman preset uses the reconstruction training plan. Current fitting
backpropagates sensor reconstruction. Latent dynamics contribute validation
diagnostics, and a latent least-squares readout supplies RUL. The paper learns
controllable degradation dynamics. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Update the encoder and
decoder using reconstruction MSE. Inspect transition and observable errors
during validation. Fit an affine least-squares RUL readout from training
observables at prediction time.

The default components are model=koopman, encoder=koopman_lstm,
decoder=koopman_lstm, operator=conditioned_koopman. The configured loss slots
are supervised=mse, validation=mse, validation_prediction=mse,
validation_observable=mse. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.

References
----------
Deep Koopman Operator-based degradation modelling (2023).
https://arxiv.org/abs/2308.01690

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("koopman", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
import torch
import torch.nn as nn

from rulforge.architectures.registry import build_auxiliary, build_decoder, build_encoder, require_output
from rulforge.trainers.prediction import koopman_predictions


class KIDM(nn.Module):
    """Reconstruct sensor sequences and evolve learned degradation observables.

    Parameters
    ----------
    params : mapping
        Geometry (window_size, n_features, obsdim), recurrent hidden_dim and
        optional n_lstm_layers (default 2). Include device for the convenience
        prediction method.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, params, feature_extractor=None, selections=None):
        """See the class documentation for initialization parameters."""
        super(KIDM, self).__init__()
        params = dict(params)
        self.params = params
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            length, channels = feature_extractor.output_shape(params['window_size'], params['n_features'])
            params.update(window_size=length, n_features=channels, indim=length * channels, outdim=length * channels)

        self.norm = nn.LayerNorm(params["n_features"])

        selections = selections or {}
        recurrent = dict(hidden_dim=params["hidden_dim"], num_layers=params.get("n_lstm_layers", 2))
        self.encoder = build_encoder(
            selections.get("encoder", "koopman_lstm"), input_dim=params["n_features"],
            defaults=("koopman_lstm", dict(recurrent, output_size=params["obsdim"])))
        require_output(self.encoder, "vector")
        params["obsdim"] = self.encoder.output_size
        self.control_encoder = build_auxiliary(
            selections.get("operator", "conditioned_koopman"), contract="conditioned_koopman",
            input_dim=self.encoder.output_size,
            defaults=("conditioned_koopman", dict(hidden_dim=params["hidden_dim"])))
        self.decoder = build_decoder(
            selections.get("decoder", "koopman_lstm"), input_kind="vector",
            latent_dim=self.encoder.output_size, seq_len=params["window_size"],
            output_dim=params["n_features"], defaults=("koopman_lstm", recurrent))

    def _input(self, x):
        return self.norm(self.feature_extractor(x)) if self.feature_extractor is not None else x

    def encode(self, x, return_target=False):
        """Collect the latent representation.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Observables (batch, latent), optionally paired with the effective
            input.
        """
        return self(x, stage="encode", return_context=return_target)

    def decode(self, y):
        """Decode.

        Parameters
        ----------
        y : torch.Tensor
            Floating observables of shape (batch, latent).

        Returns
        -------
        torch.Tensor
            Decoded sequence of shape (batch, time, channels).
        """
        return self.decoder(y)

    def encode_control(self, y):
        """Calculate one conditioned transition matrix per latent vector.

        Parameters
        ----------
        y : torch.Tensor
            Floating observables of shape (batch, latent).

        Returns
        -------
        torch.Tensor
            One square latent transition matrix per row.
        """
        operators = self.control_encoder(y)
        operators = operators.view(operators.size(0), self.params['obsdim'], self.params['obsdim'])
        return operators

    def reconstruct(self, x, return_context=False):
        """Reconstruct.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        return_context : bool
            Include the intermediate tensors required by the training objective.
            Default is ``False``.
        """
        return self(x, stage="reconstruct", return_context=return_context)

    def next_observables(self, y):
        """Advance the Koopman observables with the conditioned operator.

        Parameters
        ----------
        y : torch.Tensor
            Floating observables of shape (batch, latent).

        Returns
        -------
        torch.Tensor
            Evolved observables of shape (batch, latent).
        """
        K = self.encode_control(y)
        y_next = torch.bmm(K, y.view(y.size(0), y.size(1), 1)).view(y.size(0), y.size(1))
        return y_next

    def forward(self, x, stage="forecast", return_context=False):
        """Encode, reconstruct or forecast from a sensor window.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        stage : str
            Select encode for observables, reconstruct for current input
            reconstruction, or forecast for the decoded next observables. Default
            is ``'forecast'``.
        return_context : bool
            Include the intermediate tensors required by the training objective.
            Default is ``False``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Observable vector for encode, or a sensor sequence for reconstruct or
            forecast. Context mode includes the effective input for encode and both
            input and latent for reconstruct.
        """
        x = self._input(x)
        latent = self.encoder(x)
        if stage == "encode":
            return (latent, x) if return_context else latent
        if stage == "reconstruct":
            reconstruction = self.decode(latent)
            return (reconstruction, x, latent) if return_context else reconstruction
        return self.decode(self.next_observables(latent))

    def predict_RUL(self, train_loader, test_loader, return_representation=False):
        """Fit a latent readout on training trajectories and apply it to test
        trajectories.

        Parameters
        ----------
        train_loader : iterable
            Training batches in the model's sampling format.
        test_loader : iterable
            Evaluation batches in the model's prediction format.
        return_representation : bool
            Include latent representations with forecasts. Default is ``False``.
        """
        return koopman_predictions(self, train_loader, test_loader, self.params["device"],
                                   return_representation=return_representation)

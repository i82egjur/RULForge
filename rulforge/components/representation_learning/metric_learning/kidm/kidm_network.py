import torch
import torch.nn as nn
from rulforge.components.generic.encoder_readout import _window_input, _with_encoder_readout
from rulforge.components._registry import (
    build_auxiliary,
    build_decoder,
    build_encoder,
    require_output,
)


class _KIDMNetwork(nn.Module):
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
        super().__init__()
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
            selections.get("encoder", "projected_state_lstm"), input_dim=params["n_features"],
            defaults=("projected_state_lstm", dict(recurrent, projection_dim=params["obsdim"])))
        self.encoder = _with_encoder_readout(self.encoder, selections.get("projector", "original"))
        require_output(self.encoder, "vector")
        params["obsdim"] = self.encoder.output_size
        self.control_encoder = build_auxiliary(
            selections.get("operator", "conditioned_koopman"), contract="conditioned_koopman",
            input_dim=self.encoder.output_size,
            defaults=("conditioned_koopman", dict(hidden_dim=params["hidden_dim"])))
        self.decoder = build_decoder(
            selections.get("decoder", "koopman_lstm"), input_kind="vector",
            latent_dim=self.encoder.output_size, seq_len=params["window_size"],
            output_dim=params["n_features"], output_kind="sensor_window", defaults=("koopman_lstm", recurrent))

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
        result = self.decoder(y)
        required = (y.size(0), self.params["window_size"], self.params["n_features"])
        if getattr(result, "shape", None) != required:
            raise ValueError("KIDM decoder {} must map Koopman observables to sensor windows of shape {}".format(
                type(self.decoder).__name__, required))
        return result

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
        latent = self.encoder(_window_input(self.encoder, x))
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
        from rulforge.components.representation_learning.metric_learning.least_squares import fit_latent_readout
        from rulforge.core.inference.batches import prediction_batches

        device = self.params["device"]
        self.to(device).eval()

        def encode_batch(batch):
            if isinstance(batch, dict):
                x, y = batch["x0"], batch["RUL"]
            else:
                x, y = batch
                x = x.unsqueeze(0)
            return self.encode(x.float().to(device)).cpu(), y.cpu().reshape(-1)

        def collect(loader):
            latents, targets = zip(*prediction_batches(loader, encode_batch))
            return torch.cat(latents), torch.cat(targets)

        train_latents, train_targets = collect(train_loader)
        weight, intercept = fit_latent_readout(train_latents, train_targets)
        latents, targets = collect(test_loader)
        result = (latents.mv(weight) + intercept).numpy(), targets.numpy()
        return (*result, latents.numpy()) if return_representation else result

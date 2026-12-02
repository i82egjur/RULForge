from torch import nn
from rulforge.components.generic.projectors.last_step import LastStep
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components.representation_learning.generative.dense_gaussian import sample_logvar
from rulforge.components._registry import build_decoder, build_encoder, build_regressor
from rulforge.configs.model_configuration import load_config
from rulforge.components.generic.encoder_readout import (
    _check_gaussian_output,
    _select_projector,
    _window_input,
    _with_gaussian_readout,
)


class CVAERUL(nn.Module):
    """Reconstruct with independent Gaussian branches and predict point RUL.

    Use prediction_input="features" for a recurrent readout of the encoder
    features, or "latent_mean" to regress on the Gaussian mean sequence.
    Encoder, decoder and regressor selections can override each profile's
    component defaults. The two profiles retain their original checkpoint keys.
    """

    def __init__(self, input_size, hidden_dim=None, feature_extractor=None, selections=None,
                 latent_dim=None, encoder_hidden_dim=None, feature_dim=None, dropout=None,
                 decoder_dims=None, *, prediction_input="features", decoder_hidden_dim=None,
                 rul_hidden_dim=None, rul_dense_dim=None, encoder=None,
                 projector="original", regressor=None, decoder=None):
        super().__init__()
        if prediction_input not in ("features", "latent_mean"):
            raise ValueError("prediction_input must be 'features' or 'latent_mean'")
        self.prediction_input = prediction_input
        use_features = prediction_input == "features"
        overrides = None if use_features else {"architecture": {"prediction_input": "latent_mean"}}
        preset = load_config("cvae", overrides=overrides)
        arch = preset["architecture"]
        latent_dim = arch["latent_dim"] if latent_dim is None else latent_dim
        dropout = arch["dropout"] if dropout is None else dropout
        encoder_hidden_dim = arch["encoder_hidden_dim"] if encoder_hidden_dim is None else encoder_hidden_dim
        encoder_options = dict(latent_dim=latent_dim, dropout=dropout)
        decoder_options = dict(dropout=dropout)
        if use_features:
            encoder_name = "feature_sequence_mlp"
            encoder_options.update(hidden_dim=encoder_hidden_dim,
                                   feature_dim=arch["feature_dim"] if feature_dim is None else feature_dim)
            decoder_name = "variational_mlp"
            decoder_options["hidden_dims"] = arch["decoder_dims"] if decoder_dims is None else decoder_dims
            head_name, self._head_key = "gru", "readout"
            head_options = dict(hidden_dim=preset["hidden_dim"] if hidden_dim is None else hidden_dim)
        else:
            encoder_name = "variational_dense"
            encoder_options["hidden_dim"] = encoder_hidden_dim
            decoder_name = "one_hidden_sequence_mlp"
            decoder_options["hidden_dims"] = (arch["decoder_hidden_dim"] if decoder_hidden_dim is None else decoder_hidden_dim,)
            head_name, self._head_key = "lstm_readout", "regressor"
            head_options = dict(dropout=dropout,
                                hidden_dim=arch["rul_hidden_dim"] if rul_hidden_dim is None else rul_hidden_dim,
                                dense_dim=arch["rul_dense_dim"] if rul_dense_dim is None else rul_dense_dim)

        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_size = feature_extractor.output_channels(input_size)
        selections = selections or {}
        encoder_selection = selections.get("encoder", encoder_name) if encoder is None else encoder
        projector = _select_projector(selections, projector)
        # Keep the seeded initialization order of the historical configurations.
        branches = ("encoder_l", "encoder_u") if use_features else ("encoder_u", "encoder_l")
        shared = isinstance(encoder_selection, nn.Module)
        encoder = self._build_branch(encoder_selection, encoder_name, encoder_options, input_size, projector)
        self.add_module(branches[0], encoder)
        self.add_module(branches[1], encoder if shared else self._build_branch(
            encoder_selection, encoder_name, encoder_options, input_size, projector))
        if use_features and (getattr(self.encoder_l, "feature_kind", None) != "sequence"
                             or not callable(getattr(self.encoder_l, "encode_features", None))
                             or type(getattr(self.encoder_l, "feature_size", None)) is not int):
            raise ValueError("CVAE feature regression requires an encoder exposing a time-major feature "
                             "sequence through encode_features, feature_kind and feature_size")

        self.decoder = build_decoder(
            selections.get("decoder", decoder_name) if decoder is None else decoder, input_kind="sequence",
            latent_dim=self.encoder_u.output_size, output_dim=input_size, output_kind="sensor_sequence",
            defaults=(decoder_name, decoder_options))
        readout = build_regressor(
            selections.get("regressor", head_name) if regressor is None else regressor,
            input_kind="sequence", prediction_kind="point_column",
            input_dim=self.encoder_l.feature_size if use_features else self.encoder_l.output_size,
            defaults=(head_name, head_options))
        self.add_module(self._head_key, readout)
        self.representation_readout = LastStep()

    @staticmethod
    def _build_branch(selection, name, options, channels, projector):
        encoder = build_encoder(selection, input_dim=channels, defaults=(name, options))
        if projector == "original" and encoder.output_kind == "feature_logvar_sequence":
            return encoder
        return _with_gaussian_readout(encoder, projector, "logvar_sequence", options["latent_dim"])

    @property
    def prediction_head(self):
        """Return the readout under its historical checkpoint key."""
        return self._modules[self._head_key]

    reparameterize = staticmethod(sample_logvar)

    def _encoder(self, branch):
        if branch == "l":
            return self.encoder_l
        if branch == "u":
            return self.encoder_u
        raise ValueError("branch must be 'u' or 'l'")

    def encode(self, x, *, branch=None):
        """Return the mean and log variance from the requested encoder."""
        if branch is None:
            branch = "l" if self.prediction_input == "features" else "u"
        encoder = self._encoder(branch)
        result = encoder(_window_input(encoder, x))
        return _check_gaussian_output(encoder, result, (*x.shape[:2], encoder.output_size))

    def reconstruct(self, x, sample=True, return_target=False, *, branch="u"):
        """Decode a sampled or deterministic latent sequence."""
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        mean, logvar = self.encode(x, branch=branch)
        latent = self.reparameterize(mean, logvar) if sample else mean
        reconstruction = self.decoder(latent)
        if getattr(reconstruction, "shape", None) != x.shape:
            raise ValueError("CVAE decoder {} must reconstruct effective sensor windows of shape {}; received {}".format(
                type(self.decoder).__name__, tuple(x.shape), ProjectorPipeline._shape(reconstruction)))
        result = reconstruction, mean, logvar
        return (*result, x) if return_target else result

    def forward_vae(self, x, branch="u", sample=True, return_target=False):
        """Reconstruct with the chosen encoder branch."""
        return self.reconstruct(x, sample, return_target, branch=branch)

    def forward(self, x, reconstruct=False, sample=True, return_target=False, *, branch=None):
        """Predict RUL or reconstruct the input on request."""
        if isinstance(reconstruct, str):
            branch, reconstruct = reconstruct, False
        if reconstruct:
            return self.reconstruct(x, sample, return_target, branch="u" if branch is None else branch)
        return self.predict_with_representation(x, "l" if branch is None else branch)[0]

    def predict_with_representation(self, x, branch="l"):
        """Return point RUL and the corresponding readout representation."""
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        encoder = self._encoder(branch)
        if self.prediction_input == "features":
            sequence = encoder.encode_features(_window_input(encoder, x))
            with_representation = getattr(self.prediction_head, "with_representation", None)
        else:
            sequence, _ = self.encode(x, branch=branch)
            with_representation = None
        if callable(with_representation):
            prediction, representation = with_representation(sequence)
        else:
            prediction, representation = self.prediction_head(sequence), self.representation_readout(sequence)
        if getattr(prediction, "shape", None) != (x.size(0), 1):
            raise ValueError("CVAE regressor {} must return one point column per effective window".format(
                type(self.prediction_head).__name__))
        return prediction, representation

"""Factories for independently initialized neural components.

A selection is a name or {"name": name, "hyperparameters": {...}}. Runtime
geometry comes from the data or the preceding component and cannot be overridden.
"""
from collections.abc import Mapping
from importlib import import_module
from inspect import signature
import math

from torch import nn


class ArchitectureRegistry:
    @staticmethod
    def _supports_readout(profile):
        return profile["builder"] in _READOUT_BUILDERS or profile.get("graph_contract") == "ASTGCNN"

    @staticmethod
    def selection_name(selection):
        """Extract the registry name from a component selection.

        Parameters
        ----------
        selection : str or mapping
            Registry name or specification containing a name and optional
            hyperparameters.
        """
        if isinstance(selection, str):
            return selection
        if (not isinstance(selection, Mapping) or set(selection) - {"name", "hyperparameters"}
                or not isinstance(selection.get("name"), str)
                or not isinstance(selection.get("hyperparameters", {}), Mapping)):
            raise ValueError("Architecture selection requires a name and optional hyperparameters")
        return selection["name"]

    @staticmethod
    def _entry(registry, selection):
        name = ArchitectureRegistry.selection_name(selection)
        if registry is ENCODERS:
            name = _HISTORICAL_ENCODER_IDS.get(name, name)
        if name not in registry:
            raise ValueError("Unknown architecture {!r}. Available: {}".format(name, ", ".join(sorted(registry))))
        return name, registry[name]

    @staticmethod
    def _constructor(path):
        if isinstance(path, tuple):
            path = path[0]
        module, attribute = path.rsplit(".", 1)
        if not module.startswith("rulforge."):
            module = "rulforge.components.generic." + module
        return getattr(import_module(module), attribute)

    @staticmethod
    def _signature(path):
        return signature(ArchitectureRegistry._constructor(path))

    @staticmethod
    def _build(entry, name, selection, defaults, geometry, validate_only=False, registry=None):
        matches = defaults is not None and (name == defaults[0]
                                           or (registry is not None and registry.get(defaults[0]) is entry))
        implementation = entry[0]
        options = dict(implementation[1]) if isinstance(implementation, tuple) else {}
        if matches:
            options.update(defaults[1])
        overrides = selection.get("hyperparameters", {}) if isinstance(selection, Mapping) else {}
        for key, value in overrides.items():
            if key == "input_shape" and isinstance(value, list):
                value = tuple(value)
            if key in geometry and geometry[key] != value:
                raise ValueError("{} sets {} from the input or preceding component".format(name, key))
            if key not in geometry:
                options[key] = value
        options.update(geometry)
        constructor = ArchitectureRegistry._constructor(implementation)
        try:
            bound = ArchitectureRegistry._signature(implementation).bind(**options)
        except TypeError as error:
            raise ValueError("Invalid hyperparameters for {}: {}".format(name, error)) from error
        bound.apply_defaults()
        positive = {"input_dim", "input_size", "output_dim", "out_dim", "latent_dim", "output_size",
                    "num_layers", "hidden_dim", "prev", "in_channels", "in_chans", "emb_dim",
                    "dense_size1", "dense_size2", "proj_dim", "num_heads", "num_hiddem",
                    "num_hidden", "num_hidden_lstm", "attention_size", "hidden_size1", "hidden_size2",
                    "num_layers_1_lstm", "num_hidden_1_lstm", "num_hidden2_lstm", "num_layers_lstm",
                    "seq_len", "seq_size", "filters", "channels", "n_features", "feature_dim",
                    "koopman_dim", "kernel_size", "base_filters", "noise_dim", "embed_dim", "readout_hidden_dim",
                    "projection_dim"}
        for key, value in bound.arguments.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("{} must be finite".format(key))
            if value is not None and key != "after_dropout" and (key.endswith(("dropout", "dropout_p")) or key == "p"):
                per_layer = key == "dropout" and constructor.__name__ == "StackedLSTM"
                probabilities = value if per_layer and isinstance(value, (tuple, list)) else (value,)
                if any(type(p) not in (float, int) or not 0 <= p <= 1 for p in probabilities):
                    raise ValueError("{} must be in [0, 1]".format(key))
            if key in positive and value is not None:
                if type(value) is not int or value <= 0:
                    raise ValueError("{} must be a positive integer".format(key))
            if key in ("hidden_sizes", "hidden_dims", "decoder_dims") and value is not None:
                if not isinstance(value, (list, tuple)) or (not value and key != "hidden_dims") or any(type(width) is not int or width <= 0 for width in value):
                    raise ValueError("{} must contain positive integers".format(key))
            if key == "decoder_dims" and value is not None and len(value) != 2:
                raise ValueError("decoder_dims requires exactly two widths")
        if isinstance(constructor, type) and constructor.__name__ == "MLPHead":
            options["squeeze"] = entry[2] == "point_vector"
            if options.get("out_dim", 1) != 1:
                raise ValueError("{} requires out_dim=1 for scalar RUL predictions".format(name))
        if validate_only:
            return None
        module = constructor(**options)
        if not isinstance(module, nn.Module):
            raise TypeError("An architecture constructor must return an nn.Module")
        return module

    @staticmethod
    def _encoder_geometry(entry, length, channels):
        parameters = ({"input_dim", "seq_len"} if entry is None
                      else ArchitectureRegistry._signature(entry[0]).parameters)
        sizes = dict(input_shape=(length, channels), seq_len=length, seq_size=length, input_dim=channels,
                     input_size=channels, in_channels=channels, in_chans=channels, channels=channels)
        return {key: value for key, value in sizes.items() if key in parameters}

    @staticmethod
    def build_encoder(name, *, defaults=None, initialize=True, window_shape=None, **hyperparameters):
        """Construct an encoder using its registered name or selection.

        Parameters
        ----------
        name : str or mapping
            Registry name or component specification with name and optional
            hyperparameters.
        defaults : tuple or None
            Pair (registry_name, option_mapping). Options are applied only when the
            selected name matches. Default is ``None``.
        initialize : bool
            Apply registered weight initialization after construction when
            supported. Default is ``True``.
        window_shape : tuple of int or None, optional
            Fitted (time, channels) geometry supplied to the encoder when required.
        **hyperparameters : mapping
            Named options for the selected component or resolved training
            configuration.

        Returns
        -------
        torch.nn.Module
            Encoder with the registered output contract.
        """
        if window_shape is not None:
            entry = None if isinstance(name, nn.Module) else ArchitectureRegistry._entry(ENCODERS, name)[1]
            hyperparameters = dict(ArchitectureRegistry._encoder_geometry(entry, *window_shape), **hyperparameters)
        if isinstance(name, nn.Module):
            if type(getattr(name, "output_size", None)) is not int or name.output_size < 1:
                raise TypeError("{} encoder must declare a positive integer output_size".format(type(name).__name__))
            if not isinstance(getattr(name, "output_kind", None), str):
                raise TypeError("{} encoder must declare output_kind".format(type(name).__name__))
            channels = hyperparameters.get("input_dim", hyperparameters.get("in_channels"))
            extractor = hyperparameters.get("feature_extractor")
            if channels is not None and extractor is None:
                ArchitectureRegistry._check_geometry(name, "Encoder", channels, "input_size", "in_channels", "input_dim")
            length = hyperparameters.get("seq_len")
            if extractor is None:
                ArchitectureRegistry._check_geometry(name, "Encoder", length, "window_size", "seq_len", "seq_size")
            return name
        selected, entry = ArchitectureRegistry._entry(ENCODERS, name)
        encoder = ArchitectureRegistry._build(entry, selected, name, defaults, hyperparameters, registry=ENCODERS)
        if initialize and hasattr(encoder, "initialize_weights"):
            encoder.initialize_weights()
        if not hasattr(encoder, "_readout_kinds") and selected not in ("probabilistic_lstm", "diffusion_lstm"):
            encoder.output_kind = entry[1]
        encoder.input_layout = getattr(encoder, "input_layout", "time_major")
        return encoder

    @staticmethod
    def encoder_input_layout(selection):
        """Describe the external window layout expected by a configured encoder."""
        if not isinstance(selection, nn.Module):
            _, entry = ArchitectureRegistry._entry(ENCODERS, selection)
            selection = ArchitectureRegistry._constructor(entry[0])
        return getattr(selection, "input_layout", "time_major")

    @staticmethod
    def require_output(encoder, kind):
        """Check that an encoder advertises the required output kind.

        Parameters
        ----------
        encoder : torch.nn.Module or None
            Encoder whose output shape and kind must match the downstream
            component.
        kind : str
            Required output contract advertised by the module.
        """
        actual = getattr(encoder, "output_kind", None)
        if actual != kind:
            projector = getattr(encoder, "projector", None)
            if hasattr(projector, "output_source"):
                if actual is None and kind in ("vector", "sequence"):
                    projector.required_output_kind = kind
                    return
                raise ValueError("Projector output from {} has representation {!r}, feature width {}. "
                                 "This methodology requires {!r}.".format(
                                     projector.output_source, actual, projector.output_size, kind))
            alternatives = ", ".join(sorted(name for name, (_, output) in ENCODERS.items() if output == kind))
            raise ValueError("{} encoder produces {!r}, but this methodology requires {!r}. "
                             "Supported alternatives require that contract: {}".format(
                                 type(encoder).__name__, actual, kind, alternatives or "a compatible adapter"))

    @staticmethod
    def _check_geometry(module, role, expected, *attributes):
        if expected is None:
            return
        for attribute in attributes:
            actual = getattr(module, attribute, None)
            if actual is not None and actual != expected:
                raise ValueError("{} {} declares {}={!r}; the methodology supplies or requires {!r}".format(
                    role, type(module).__name__, attribute, actual, expected))

    @staticmethod
    def build_regressor(name, *, input_kind=None, prediction_kind=None, defaults=None,
                        validate_only=False, **hyperparameters):
        """Validate or construct a regressor with the specified prediction contract.

        Parameters
        ----------
        name : str or mapping
            Registry name or component specification with name and optional
            hyperparameters.
        input_kind : str or None
            Required input representation kind, such as vector or sequence. Default
            is ``None``.
        prediction_kind : str or None
            Required point or probabilistic output contract. Default is ``None``.
        defaults : tuple or None
            Pair (registry_name, option_mapping). Options are applied only when the
            selected name matches. Default is ``None``.
        validate_only : bool
            Validate the registry selection without creating a module. Default is
            ``False``.
        **hyperparameters : mapping
            Named options for the selected component or resolved training
            configuration.

        Returns
        -------
        torch.nn.Module or None
            Configured readout, or None in validation-only mode.

        Notes
        -----
        Compatible readout contracts distinguish point columns (batch, 1), point
        vectors (batch,), Gaussian moments and evidential outputs. The encoder and
        training objective must agree with the selected readout.
        """
        if isinstance(name, nn.Module):
            selected = type(name).__name__
            for attribute, required in (("input_kind", input_kind), ("prediction_kind", prediction_kind)):
                declared = getattr(name, attribute, required)
                if required is not None and declared != required:
                    raise ValueError("{} declares {}={!r}, expected {!r}".format(
                        selected, attribute, declared, required))
            width = hyperparameters.get("input_dim")
            actual = getattr(name, "input_size", getattr(name, "in_features", getattr(name, "input_dim", width)))
            if width is not None and actual != width:
                raise ValueError("{} expects input width {}, received {}".format(selected, actual, width))
            kind = prediction_kind or getattr(name, "prediction_kind", None)
            if kind in ("point_column", "point_vector") and getattr(name, "out_features", 1) != 1:
                raise ValueError("{} requires one output for scalar RUL".format(selected))
            if type(name) is nn.Linear and kind not in (None, "point_column", "point_vector", "health_sequence"):
                raise ValueError("{} produces a tensor with an output feature axis, expected {!r}".format(
                    selected, kind))
            ArchitectureRegistry._check_geometry(name, "Regressor", hyperparameters.get("output_dim"), "output_dim")
            return name
        selected, entry = ArchitectureRegistry._entry(REGRESSORS, name)
        if input_kind is not None and input_kind != entry[1]:
            raise ValueError("{} requires {} latents, received {}".format(selected, entry[1], input_kind))
        if prediction_kind is not None and prediction_kind != entry[2]:
            raise ValueError("{} returns {} predictions, expected {}".format(selected, entry[2], prediction_kind))
        # Existing implementations use one of these argument names for latent width.
        width = hyperparameters.pop("input_dim", None)
        if width is not None:
            parameters = ArchitectureRegistry._signature(entry[0]).parameters
            key = next(key for key in ("input_dim", "latent_dim", "prev") if key in parameters)
            if key in hyperparameters and hyperparameters[key] != width:
                raise ValueError("Conflicting input dimensions for " + selected)
            hyperparameters[key] = width
        if entry[2] == "point_column" and "out_dim" in ArchitectureRegistry._signature(entry[0]).parameters:
            if hyperparameters.setdefault("out_dim", 1) != 1:
                raise ValueError("{} requires out_dim=1 for scalar RUL predictions".format(selected))
        if selected in ("mlp", "mlp_vector"):
            hyperparameters["squeeze"] = selected == "mlp_vector"
            hyperparameters.setdefault("out_dim", 1)
        regressor = ArchitectureRegistry._build(entry, selected, name, defaults, hyperparameters,
                           validate_only=validate_only, registry=REGRESSORS)
        if regressor is not None:
            regressor.input_kind, regressor.prediction_kind = entry[1:]
        return regressor

    @staticmethod
    def build_decoder(name, *, input_kind=None, output_kind=None, defaults=None, **hyperparameters):
        """Construct a decoder for the required latent input kind.

        Parameters
        ----------
        name : str or mapping
            Registry name or component specification with name and optional
            hyperparameters.
        input_kind : str or None
            Required input representation kind, such as vector or sequence. Default
            is ``None``.
        defaults : tuple or None
            Pair (registry_name, option_mapping). Options are applied only when the
            selected name matches. Default is ``None``.
        **hyperparameters : mapping
            Named options for the selected component or resolved training
            configuration.

        Returns
        -------
        torch.nn.Module
            Configured decoder.
        """
        if isinstance(name, nn.Module):
            declared = getattr(name, "input_kind", input_kind)
            if input_kind is not None and declared != input_kind:
                raise ValueError("{} requires {!r}, received {!r}".format(type(name).__name__, declared, input_kind))
            dimensions = (("latent_dim", "input_size", "input_dim", "in_features"),
                          ("output_dim", "out_features"), ("seq_len",), ("in_channels",),
                          ("n_features",), ("channels_first",))
            for attributes in dimensions:
                expected = next((hyperparameters[key] for key in attributes if key in hyperparameters), None)
                ArchitectureRegistry._check_geometry(name, "Decoder", expected, *attributes)
            declared = getattr(name, "output_kind", output_kind)
            if output_kind is not None and declared != output_kind:
                raise ValueError("Decoder {} produces {!r}; the reconstruction objective requires {!r}".format(
                    type(name).__name__, declared, output_kind))
            return name
        selected, entry = ArchitectureRegistry._entry(DECODERS, name)
        if input_kind is not None and input_kind != entry[1]:
            raise ValueError("{} requires {} latents, received {}".format(selected, entry[1], input_kind))
        decoder = ArchitectureRegistry._build(entry, selected, name, defaults, hyperparameters, registry=DECODERS)
        decoder.input_kind = entry[1]
        if output_kind is not None and getattr(decoder, "output_kind", None) != output_kind:
            raise ValueError("Decoder {!r} produces {!r}; the reconstruction objective requires {!r}".format(
                selected, getattr(decoder, "output_kind", None), output_kind))
        return decoder

    @staticmethod
    def build_auxiliary(name, *, contract, defaults=None, **geometry):
        """Construct a registered auxiliary component for a specified contract.

        Parameters
        ----------
        name : str or mapping
            Registry name or component specification with name and optional
            hyperparameters.
        contract : str
            Required component or model contract.
        defaults : tuple or None
            Pair (registry_name, option_mapping). Options are applied only when the
            selected name matches. Default is ``None``.
        **geometry : dict
            Keyword options passed through to the component or operation.

        Returns
        -------
        torch.nn.Module
            Configured auxiliary component.
        """
        selected, entry = ArchitectureRegistry._entry(AUXILIARIES, name)
        if selected != contract:
            raise ValueError("This methodology requires auxiliary {!r}, received {!r}".format(contract, selected))
        return ArchitectureRegistry._build(entry, selected, name, defaults, geometry)

    @staticmethod
    def validate_selections(config):
        """Validate architecture registry names and configured options.

        Parameters
        ----------
        config : mapping
            Resolved configuration containing the options for this operation.
        """
        for role, selection in config.items():
            if role == "projector":
                from rulforge.components.generic.projectors.pipeline import (
                    _NAMED_PROJECTORS,
                    projector_stages,
                )

                if selection != "original":
                    for stage in projector_stages(selection):
                        name = ArchitectureRegistry.selection_name(stage)
                        if name not in _NAMED_PROJECTORS:
                            raise ValueError(f"Unknown projector {name!r}")
                continue
            elif role.endswith("encoder"):
                choices = ENCODERS
            elif role.endswith("regressor"):
                choices = REGRESSORS
            elif role == "decoder":
                choices = DECODERS
            elif role in ("model", "pretrainer", "teacher", "student"):
                ArchitectureRegistry.selection_name(selection)
                continue
            else:
                choices = AUXILIARIES
            ArchitectureRegistry._entry(choices, selection)


_LSTM = "rulforge.components.generic.encoders.recurrent.lstm.LSTMEncoder"
_RECURRENT_PROJECTION = "rulforge.components.generic.encoders.recurrent.projected.recurrent_projection"
_DENSE_VARIATIONAL = "rulforge.components.representation_learning.generative.dense_gaussian.DenseVariationalEncoder"
_PROBABILISTIC_LSTM = "rulforge.components.generic.encoders.probabilistic.gaussian_recurrent.ProbabilisticLSTM"
_INCEPTION = "rulforge.components.direct_regression.variational.inception_conv2d.inception_conv2d.DeVolInceptionEncoder"
_HISTORICAL_ENCODER_IDS = {"inception_conv1d": "devol_inception", "inception_conv2d": "devol_inception_18"}

# Encoder entries declare the meaning and rank of their latent output.
ENCODERS = {
    "qdr_temporal": ("rulforge.components.generic.encoders.hybrid.qdr.qdr.CompactTemporalEncoder", "vector"),
    "devol_inception": (_INCEPTION, "vector"),
    "devol_inception_18": ((_INCEPTION, dict(require_18_sensors=True)), "vector"),
    "recurrent_projection": (_RECURRENT_PROJECTION, "vector"),
    "inception_time": ("rulforge.components.generic.encoders.convolutional.inception_time.inception_module.inception_time", "vector"),
    "multiview_cnn": ("rulforge.components.generic.encoders.convolutional.multiview.multiview_cnn", "vector"),
    "gated_transformer": ("rulforge.components.generic.encoders.attention.transformer.gated.GatedTransformerEncoder", "transformer_vector"),
    "masked_variational_lstm": ("rulforge.components.direct_regression.masked_gaussian.MaskedVariationalLSTM", "logvar_vector"),
    "lstm": (_LSTM, "vector"),
    "projected_state_lstm": ((_LSTM, dict(hidden_dim=128, dropout=0.1,
                                     projection_dim=32, readout="hidden")), "vector"),
    "pooled_conv": ("rulforge.components.generic.encoders.convolutional.pooled_conv.PooledConv", "vector"),
    "bayesian_lstm": ("rulforge.components.direct_regression.variational.recurrent.bayesian_lstm.FlipoutLSTMEncoder", "sampled_sequence"),
    "stacked_lstm": ("rulforge.components.generic.encoders.recurrent.stacked_lstm.StackedLSTM", "vector"),
    "bidirectional_lstm": ((_LSTM, dict(hidden_dim=24, dropout=0.1,
                                     bidirectional=True, normalize=True)), "vector"),
    "probabilistic_lstm": (_PROBABILISTIC_LSTM, "normal"),
    "diffusion_lstm": ((_PROBABILISTIC_LSTM, dict(num_hidden_1_lstm=64, num_hidden2_lstm=4,
                                 dropout=0.1, attention=True, diffusion=True)), "diffusion"),
    "lstm_state": ((_LSTM, dict(readout="state")), "lstm_state"),
    "convolutional": ("rulforge.components.generic.encoders.convolutional.cnn.TemporalConvEncoder", "vector"),
    "convolutional_rbm": ("rulforge.components.representation_learning.generative.energy_based.rbm.ConvolutionalRBM", "feature_map"),
    "variational_dense": (_DENSE_VARIATIONAL, "logvar_sequence"),
    "feature_sequence_mlp": ((_DENSE_VARIATIONAL, dict(feature_dim=7, dropout_last=True,
                              module_names=("network", "fc_mu", "fc_logvar"))), "feature_logvar_sequence"),
    "gru": ("rulforge.components.generic.encoders.recurrent.gru_layer.GRUEncoder", "gru_state"),
    "sam_bigru": ("rulforge.components.representation_learning.generative.attention_gru.SAMBiGRU", "bidirectional_sequence"),
    "similarity_attention": ("rulforge.components.similarity.autoencoders.encoder.SimilarityEncoder", "masked_sequence"),
}


_MLP = "rulforge.components.generic.regressors.deterministic.mlp.mlp.MLPHead"

# Regressor entries declare (latent input, prediction output).
REGRESSORS = {
    "survival_head": ("rulforge.components.survival.heads.survival_head.SurvivalHead", "vector", "survival_parameters"),
    "weibull_ph_head": ("rulforge.components.survival.heads.weibull_ph.WeibullPHHead", "vector", "survival_parameters"),
    "positive_gaussian": ("rulforge.components.direct_regression.positive_gaussian.PositiveGaussianHead", "vector", "normal_column"),
    "linear": ("rulforge.components.generic.regressors.deterministic.linear.linear", "vector", "point_column"),
    "masked_linear": ("rulforge.components.generic.regressors.deterministic.linear.linear", "masked_sequence", "health_sequence"),
    "gaussian_mlp": ("rulforge.components.generic.layers.distributions.GaussianNet", "vector", "normal_column"),
    "sigmoid_linear": ("rulforge.components.generic.regressors.deterministic.sigmoid_column.SigmoidColumnHead", "vector", "point_column"),
    "evidential": ("rulforge.components.representation_learning.generative.evidential_head.EvidentialHead", "vector", "evidential"),
    "mlp": (_MLP, "vector", "point_column"),
    "siamese_mlp": ((_MLP, dict(hidden_dims=(64,), dropout=0.5, activation="tanh", named=True,
                              after_dropout="relu")), "vector", "point_vector"),
    "bayesian_mlp": ("rulforge.components.direct_regression.variational.bayesian_head.BayesianHead", "vector", "normal_column"),
    "gru": ("rulforge.components.generic.regressors.deterministic.gru.GRUReadout", "sequence", "point_column"),
    "mlp_vector": (_MLP, "vector", "point_vector"),
    "dense_column": ((_MLP, dict(hidden_dims=(100,), inplace=True)), "vector", "point_column"),
    "recurrent_mlp": ((_MLP, dict(hidden_dims=(32, 16), dropout=0.2, input_dropout=0.2, named=True,
                                names=("fc1", "fc2", "fc_out"))), "vector", "point_vector"),
    "contrastive_mlp": ((_MLP, dict(container_name="net", dropout_last=False)), "vector", "point_vector"),
    "affine": ("rulforge.components.generic.regressors.probabilistic.affine_moments.AffineMomentHead", "vector", "point_column"),
    "tanh_mlp": ((_MLP, dict(input_dim=32, hidden_dims=(200,), dropout=0.2, activation="tanh",
                            container_name="net")), "vector", "point_column"),
    "gaussian_linear": ("rulforge.components.direct_regression.gaussian_head.GaussianRegressionHead", "diffusion", "normal"),
    "convolutional_mlp": ((_MLP, dict(dropout=0.2, inplace=True, input_batch_norm=True,
                              container_name="layers")), "vector", "point_vector"),
    "lstm_readout": ("rulforge.components.generic.regressors.deterministic.lstm.RULRegressor", "sequence", "point_column"),
}



_MLP_DECODER = "rulforge.components.generic.decoders.dense.sequence_mlp.MLPDecoder"
_VARIATIONAL_RECONSTRUCTION = (
    _MLP_DECODER, "sequence", "Sensor sequence (B, T, output_dim)",
    "Reparameterized Gaussian samples", ("variational reconstruction",))

DECODERS = {
    "similarity_attention": (
        "rulforge.components.similarity.autoencoders.decoder.SimilarityDecoder", "masked_sequence",
        "Sensor sequence (B, T, output_dim)", "Optional Boolean validity mask (B, T)",
        ("health indicator and reconstruction",)),
    "gaussian_mlp": (
        "rulforge.components.generic.layers.distributions.GaussianNet", "vector",
        "Gaussian mean and positive scale, each (..., output_dim)", "Sequential VAE supplies sampled latent coordinates",
        ("sequential variational ELBO",)),
    "koopman_lstm": (
        "rulforge.components.representation_learning.metric_learning.koopman_decoder.KoopmanDecoder", "vector",
        "Sensor sequence (B, seq_len, output_dim)", "Latent vector, optionally advanced by a dynamics operator",
        ("window reconstruction", "conditioned dynamics reconstruction and validation"), True),
    "recurrent": (
        "rulforge.components.generic.decoders.recurrent.attention.AttentionDecoder", "vector",
        "Sensor sequence (B, seq_len, output_dim)", "Vector input or an explicit draw from a Gaussian latent",
        ("window reconstruction", "joint variational reconstruction"), True),
    "seq2seq_lstm": (
        "rulforge.components.generic.decoders.recurrent.seq2seq.Seq2SeqDecoder", "lstm_state",
        "Point RUL (B, 1) and temporal attention weights (B, T)", "Decoder input window, encoder sequence and (hidden, cell) state",
        ("supervised regression", "inference")),
    "convolutional": (
        "rulforge.components.generic.decoders.convolutional.cnn.TemporalConvDecoder", "vector",
        "Channels-first sensor sequence (B, in_channels, reconstructed time)",
        "Convolution geometry; paired plan aligns input and reconstruction lengths",
        ("paired window reconstruction",)),
    "variational_mlp": _VARIATIONAL_RECONSTRUCTION,
    "one_hidden_sequence_mlp": (
        (_MLP_DECODER, dict(latent_dim=7, output_dim=28, hidden_dims=(20,), container_name="net", dropout_last=True)),
        *_VARIATIONAL_RECONSTRUCTION[1:]),
    "conditional_generator": (
        "rulforge.components.representation_learning.generative.conditional_generator.ConditionalGenerator", "conditional_noise",
        "Synthetic sensor windows (B, T, C) or (B, C, T) according to output layout",
        "Noise (B, noise_dim) and conditioning RUL (B, 1)", ("adversarial updates",)),
}


AUXILIARIES = {
    "contrastive_projection": ("rulforge.components.generic.projectors.projection_head.ProjectionHead",),
    "koopman_projection": ("rulforge.components.generic.projectors.latent_projection.LatentProjection",),
    "gaussian_latent_mlp": ("rulforge.components.generic.layers.distributions.GaussianNet",),
    "koopman_operator": ("rulforge.components.representation_learning.metric_learning.koopman.koopman_operator.KoopmanOperator",),
    "conditioned_koopman": ("rulforge.components.representation_learning.metric_learning.kidm.conditioned_operator.ConditionedOperator",),
    "pair_encoder": ("rulforge.components.representation_learning.metric_learning.pair_encoder.PairEncoder",),
    "discriminator": ("rulforge.components.representation_learning.generative.adversarial.discriminator.RULDiscriminator",),
}

_READOUT_BUILDERS = frozenset((
    "catalog_model", "component_predictor", "gaussian_rul", "recurrent_rul", "gated_transformer",
    "cnn_baseline", "cnn_autoencoder", "pair_encoder", "recurrent_variational", "koopman_vae",
    "seq2seq", "bayesian_rul", "distillation", "rbm",
    "cvae_rul", "siamese", "contrastive_views", "contrastive_anchor", "kidm", "stochastic_temporal",
))


_supports_readout = ArchitectureRegistry._supports_readout
selection_name = ArchitectureRegistry.selection_name
_entry = ArchitectureRegistry._entry
_constructor = ArchitectureRegistry._constructor
_signature = ArchitectureRegistry._signature
_build = ArchitectureRegistry._build
build_encoder = ArchitectureRegistry.build_encoder
encoder_input_layout = ArchitectureRegistry.encoder_input_layout
require_output = ArchitectureRegistry.require_output
build_regressor = ArchitectureRegistry.build_regressor
build_decoder = ArchitectureRegistry.build_decoder
build_auxiliary = ArchitectureRegistry.build_auxiliary
validate_selections = ArchitectureRegistry.validate_selections

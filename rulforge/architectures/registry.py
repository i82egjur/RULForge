"""Factories for independently initialized neural components.

A selection is a name or {"name": name, "hyperparameters": {...}}. Runtime
geometry comes from the data or the preceding component and cannot be overridden.
"""
from collections import namedtuple
from collections.abc import Mapping
from importlib import import_module
from inspect import signature
import math

from torch import nn


# Encoder entries declare the meaning and rank of their latent output.
ENCODERS = {
    "qdr_temporal": ("encoders.qdr.CompactTemporalEncoder", "vector"),
    "bayesrul_linear": ("encoders.bayesrul.Linear", "vector"),
    "bayesrul_conv": ("encoders.bayesrul.Conv", "vector"),
    "bayesrul_conv2": ("encoders.bayesrul.Conv2", "vector"),
    "bayesrul_inception": ("encoders.bayesrul.Inception", "vector"),
    "conv_projected_lstm": ("encoders.projected_recurrent.conv_projected_lstm", "vector"),
    "inception_time": ("encoders.temporal_convolution.inception_time", "vector"),
    "residual_shrinkage_lstm": ("encoders.projected_recurrent.ResidualShrinkageLSTM", "vector"),
    "multiview_cnn": ("encoders.temporal_convolution.multiview_cnn", "vector"),
    "multiscale_conv": ("encoders.temporal_convolution.multiscale_conv", "vector"),
    "catalog_lstm": ("encoders.projected_recurrent.catalog_lstm", "vector"),
    "xcm": ("encoders.temporal_convolution.XCMEncoder", "vector"),
    "temporal_conv": ("encoders.temporal_convolution.temporal_conv", "vector"),
    "gated_transformer": ("encoders.gated_transformer.GatedTransformerEncoder", "transformer_vector"),
    "masked_variational_lstm": ("encoders.nahuel_rvae.MaskedVariationalLSTM", "logvar_vector"),
    "koopman_lstm": ("encoders.recurrent.koopman_lstm", "vector"),
    "pooled_conv": ("encoders.siamese.PooledConv", "vector"),
    "last_state_lstm": ("encoders.recurrent.last_state_lstm", "vector"),
    "bayesian_lstm": ("encoders.bayesian_lstm.BayesianLSTM", "sampled_sequence"),
    "stacked_lstm": ("encoders.recurrent.StackedLSTM", "vector"),
    "bidirectional_lstm": ("encoders.recurrent.bidirectional_lstm", "vector"),
    "gaussian_lstm": ("encoders.probabilistic_lstm.gaussian_lstm", "normal"),
    "diffusion_lstm": ("encoders.probabilistic_lstm.diffusion_lstm", "diffusion"),
    "seq2seq_lstm": ("encoders.recurrent.seq2seq_lstm", "lstm_state"),
    "ranking_lstm": ("encoders.ranking.RankingAttentionEncoder", "ranking_sequence"),
    "convolutional": ("encoders.convolutional.Encoder", "vector"),
    "convolutional_rbm": ("encoders.rbm.ConvolutionalRBM", "feature_map"),
    "cvae_features": ("encoders.variational_dense.cvae_features", "feature_logvar_sequence"),
    "corrected_cvae": ("encoders.variational_dense.corrected_cvae", "logvar_sequence"),
    "sam_bigru": ("encoders.sequential.SAMBiGRU", "bidirectional_sequence"),
    "similarity_attention": ("encoders.similarity.SimilarityEncoder", "masked_sequence"),
}

# Regressor entries declare (latent input, prediction output).
REGRESSORS = {
    "positive_gaussian": ("regressors.gaussian.PositiveGaussianHead", "vector", "normal_column"),
    "rul_failure": ("regressors.dense.RULFailureHeads", "vector", "rul_failure_columns"),
    "health_indicator": ("regressors.dense.linear", "masked_sequence", "health_sequence"),
    "gaussian_mlp": ("regressors.gaussian.GaussianNet", "vector", "normal_column"),
    "sigmoid_linear": ("regressors.evidential.SigmoidColumnHead", "vector", "point_column"),
    "evidential": ("regressors.evidential.EvidentialHead", "vector", "evidential"),
    "siamese_mlp": ("regressors.dense.siamese_mlp", "vector", "point_vector"),
    "bayesian_mlp": ("regressors.bayesian.BayesianHead", "vector", "normal_column"),
    "gru": ("regressors.sequence.GRUReadout", "sequence", "point_column"),
    "linear": ("regressors.dense.linear", "vector", "point_column"),
    "mlp": ("regressors.dense.MLPHead", "vector", "point_column"),
    "mlp_vector": ("regressors.dense.MLPHead", "vector", "point_vector"),
    "dense_column": ("regressors.dense.dense_column", "vector", "point_column"),
    "recurrent_mlp": ("regressors.dense.recurrent_mlp", "vector", "point_vector"),
    "contrastive_mlp": ("regressors.dense.contrastive_mlp", "vector", "point_vector"),
    "affine": ("regressors.gaussian.RegressorHead", "vector", "point_column"),
    "koopman_mlp": ("regressors.dense.koopman_mlp", "vector", "point_column"),
    "gaussian_linear": ("regressors.gaussian.GaussianRegressionHead", "diffusion", "normal"),
    "convolutional_mlp": ("regressors.dense.convolutional_mlp", "vector", "point_vector"),
    "corrected_cvae_lstm": ("regressors.sequence.RULRegressor", "sequence", "point_column"),
}

Decoder = namedtuple("Decoder", "implementation input_kind output auxiliaries stages window_reconstruction",
                     defaults=(False,))

DECODERS = {
    "similarity_attention": Decoder(
        "decoders.similarity.SimilarityDecoder", "masked_sequence",
        "Sensor sequence (B, T, output_dim)", "Optional Boolean validity mask (B, T)",
        ("health indicator and reconstruction",)),
    "gaussian_mlp": Decoder(
        "regressors.gaussian.GaussianNet", "vector",
        "Gaussian mean and positive scale, each (..., output_dim)", "Sequential VAE supplies sampled latent coordinates",
        ("sequential variational ELBO",)),
    "koopman_lstm": Decoder(
        "decoders.recurrent.KoopmanDecoder", "vector",
        "Sensor sequence (B, seq_len, output_dim)", "Latent vector, optionally advanced by a dynamics operator",
        ("window reconstruction", "conditioned dynamics reconstruction and validation"), True),
    "recurrent": Decoder(
        "decoders.recurrent.AttentionDecoder", "vector",
        "Sensor sequence (B, seq_len, output_dim)", "Vector input or an explicit draw from a Gaussian latent",
        ("window reconstruction", "joint variational reconstruction"), True),
    "seq2seq_lstm": Decoder(
        "decoders.recurrent.Seq2SeqDecoder", "lstm_state",
        "Point RUL (B, 1) and temporal attention weights (B, T)", "Decoder input window, encoder sequence and (hidden, cell) state",
        ("supervised regression", "inference")),
    "convolutional": Decoder(
        "decoders.convolutional.Decoder", "vector",
        "Channels-first sensor sequence (B, in_channels, reconstructed time)",
        "Convolution geometry; paired plan aligns input and reconstruction lengths",
        ("paired window reconstruction",)),
    "cvae_mlp": Decoder(
        "decoders.variational_dense.cvae_mlp", "sequence",
        "Sensor sequence (B, T, output_dim)", "Reparameterized Gaussian samples",
        ("variational reconstruction",)),
    "corrected_cvae_mlp": Decoder(
        "decoders.variational_dense.corrected_cvae_mlp", "sequence",
        "Sensor sequence (B, T, output_dim)", "Reparameterized Gaussian samples",
        ("variational reconstruction",)),
    "conditional_generator": Decoder(
        "decoders.conditional.ConditionalGenerator", "conditional_noise",
        "Synthetic sensor windows (B, T, C) or (B, C, T) according to output layout",
        "Noise (B, noise_dim) and conditioning RUL (B, 1)", ("adversarial updates",)),
}

AUXILIARIES = {
    "gaussian_latent_mlp": ("regressors.gaussian.GaussianNet",),
    "koopman_projection": ("components.koopman.LatentProjection",),
    "koopman_operator": ("components.koopman.KoopmanOperator",),
    "conditioned_koopman": ("components.koopman.ConditionedOperator",),
    "contrastive_projection": ("components.projection.ProjectionHead",),
    "pair_encoder": ("compositions.PairEncoder",),
    "discriminator": ("discriminator.RULDiscriminator",),
}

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


def _entry(registry, selection):
    name = selection_name(selection)
    if name not in registry:
        raise ValueError("Unknown architecture {!r}. Available: {}".format(name, ", ".join(sorted(registry))))
    return name, registry[name]


def _constructor(path):
    module, attribute = path.rsplit(".", 1)
    if not module.startswith("rulforge."):
        module = "rulforge.architectures." + module
    return getattr(import_module(module), attribute)


def _build(entry, name, selection, defaults, geometry, validate_only=False):
    options = dict(defaults[1]) if defaults is not None and name == defaults[0] else {}
    overrides = selection.get("hyperparameters", {}) if isinstance(selection, Mapping) else {}
    for key, value in overrides.items():
        if key == "input_shape" and isinstance(value, list):
            value = tuple(value)
        if key in geometry and geometry[key] != value:
            raise ValueError("{} sets {} from the input or preceding component".format(name, key))
        if key not in geometry:
            options[key] = value
    options.update(geometry)
    constructor = _constructor(entry[0])
    try:
        bound = signature(constructor).bind(**options)
    except TypeError as error:
        raise ValueError("Invalid hyperparameters for {}: {}".format(name, error)) from error
    bound.apply_defaults()
    positive = {"input_dim", "input_size", "output_dim", "out_dim", "latent_dim", "output_size",
                "num_layers", "hidden_dim", "prev", "in_channels", "in_chans", "emb_dim",
                "dense_size1", "dense_size2", "proj_dim", "num_heads", "num_hiddem",
                "num_hidden", "num_hidden_lstm", "attention_size", "hidden_size1", "hidden_size2",
                "num_layers_1_lstm", "num_hidden_1_lstm", "num_hidden2_lstm", "num_layers_lstm",
                "seq_len", "seq_size", "filters", "channels", "n_features", "feature_dim",
                "koopman_dim", "kernel_size", "base_filters", "noise_dim", "embed_dim", "readout_hidden_dim"}
    for key, value in bound.arguments.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("{} must be finite".format(key))
        if value is not None and (key.endswith(("dropout", "dropout_p")) or key == "p"):
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError("{} must be in [0, 1]".format(key))
        if key in positive and value is not None:
            if type(value) is not int or value <= 0:
                raise ValueError("{} must be a positive integer".format(key))
        if key in ("hidden_sizes", "hidden_dims", "decoder_dims") and value is not None:
            if not isinstance(value, (list, tuple)) or (not value and key != "hidden_dims") or any(type(width) is not int or width <= 0 for width in value):
                raise ValueError("{} must contain positive integers".format(key))
        if key == "decoder_dims" and len(value) != 2:
            raise ValueError("decoder_dims requires exactly two widths")
    if validate_only:
        return None
    module = constructor(**options)
    if not isinstance(module, nn.Module):
        raise TypeError("An architecture constructor must return an nn.Module")
    return module


def build_encoder(name, *, defaults=None, initialize=True, **hyperparameters):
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
    **hyperparameters : mapping
        Named options for the selected component or resolved training
        configuration.

    Returns
    -------
    torch.nn.Module
        Encoder with the registered output contract.
    """
    if isinstance(name, nn.Module):
        if type(getattr(name, "output_size", None)) is not int or name.output_size < 1:
            raise TypeError("A custom encoder must declare a positive integer output_size")
        return name
    selected, entry = _entry(ENCODERS, name)
    encoder = _build(entry, selected, name, defaults, hyperparameters)
    if initialize and hasattr(encoder, "initialize_weights"):
        encoder.initialize_weights()
    encoder.output_kind = entry[1]
    return encoder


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
    if getattr(encoder, "output_kind", None) != kind:
        raise ValueError("Encoder produces {!r}, but this methodology requires {!r}".format(
            getattr(encoder, "output_kind", None), kind))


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
        return name
    selected, entry = _entry(REGRESSORS, name)
    if input_kind is not None and input_kind != entry[1]:
        raise ValueError("{} requires {} latents, received {}".format(selected, entry[1], input_kind))
    if prediction_kind is not None and prediction_kind != entry[2]:
        raise ValueError("{} returns {} predictions, expected {}".format(selected, entry[2], prediction_kind))
    # Existing implementations use one of these argument names for latent width.
    if "input_dim" in hyperparameters:
        width = hyperparameters.pop("input_dim")
        constructor = _constructor(entry[0])
        key = next(key for key in ("input_dim", "latent_dim", "prev") if key in signature(constructor).parameters)
        if key in hyperparameters and hyperparameters[key] != width:
            raise ValueError("Conflicting input dimensions for " + selected)
        hyperparameters[key] = width
    if entry[2] == "point_column" and "out_dim" in signature(_constructor(entry[0])).parameters:
        if hyperparameters.setdefault("out_dim", 1) != 1:
            raise ValueError("{} requires out_dim=1 for scalar RUL predictions".format(selected))
    if selected in ("mlp", "mlp_vector"):
        hyperparameters["squeeze"] = selected == "mlp_vector"
        hyperparameters.setdefault("out_dim", 1)
    regressor = _build(entry, selected, name, defaults, hyperparameters, validate_only=validate_only)
    if regressor is not None:
        regressor.input_kind, regressor.prediction_kind = entry[1:]
    return regressor


def build_decoder(name, *, input_kind=None, defaults=None, **hyperparameters):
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
    selected, entry = _entry(DECODERS, name)
    if input_kind is not None and input_kind != entry[1]:
        raise ValueError("{} requires {} latents, received {}".format(selected, entry[1], input_kind))
    decoder = _build(entry, selected, name, defaults, hyperparameters)
    decoder.input_kind = entry[1]
    return decoder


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
    selected, entry = _entry(AUXILIARIES, name)
    if selected != contract:
        raise ValueError("This methodology requires auxiliary {!r}, received {!r}".format(contract, selected))
    return _build(entry, selected, name, defaults, geometry)


def validate_selections(config):
    """Validate architecture registry names and configured options.

    Parameters
    ----------
    config : mapping
        Resolved configuration containing the options for this operation.
    """
    for role, selection in config.items():
        if role.endswith("encoder"):
            choices = ENCODERS
        elif role.endswith("regressor") or role == "ranking_head":
            choices = REGRESSORS
        elif role == "decoder":
            choices = DECODERS
        elif role in ("model", "pretrainer", "teacher", "student"):
            selection_name(selection)
            continue
        else:
            choices = AUXILIARIES
        _entry(choices, selection)

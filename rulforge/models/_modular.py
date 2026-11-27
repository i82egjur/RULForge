"""Resolve and assemble the component predictor through the standard trainer."""
from collections.abc import Mapping
from inspect import signature

from torch import nn

from rulforge.architectures.compositions import EncodedRegressor
from rulforge.architectures.registry import (
    DECODERS, ENCODERS, REGRESSORS, _build, _constructor, _entry,
    build_decoder, build_encoder, build_regressor, selection_name,
)
from rulforge.losses import loss_selection, stage_group
from rulforge.trainers.protocols import PROTOCOLS
from rulforge.trainers.strategies.fine_tuning import ParameterSelection


POINT = ("point_column", "point_vector")
GAUSSIAN = ("normal_column",)
WINDOW_DECODERS = tuple(name for name, entry in DECODERS.items() if entry.window_reconstruction)
INPUT_GEOMETRY = ("input_dim", "input_size", "in_channels", "channels", "seq_len", "input_shape")


def modular_defaults(defaults, overrides):
    """Fill the existing configuration schema for the chosen component plan."""
    training = overrides.get("training", {})
    architectures = overrides.get("architectures", {})
    if not isinstance(training, Mapping) or not isinstance(architectures, Mapping):
        raise TypeError("Expected configuration objects at training and architectures")
    protocol = training.get("protocol", "supervised")
    if not isinstance(protocol, str) or protocol not in PROTOCOLS or PROTOCOLS[protocol].modular_defaults is None:
        raise ValueError("Unknown modular training.protocol {!r}. Choose from {}".format(
            protocol, ", ".join(name for name, entry in PROTOCOLS.items() if entry.modular_defaults is not None)))
    procedure = PROTOCOLS[protocol]
    extra = procedure.modular_defaults
    regressor = architectures.get("regressor", defaults["architectures"]["regressor"])
    if isinstance(regressor, Mapping) and "name" not in regressor:
        regressor = dict(regressor, name=defaults["architectures"]["regressor"])
    _, (_, _, prediction) = _entry(REGRESSORS, regressor)
    gaussian = prediction in GAUSSIAN
    defaults["training"] = dict(
        protocol=protocol, builder="component_predictor", sampling="lstm", trainer=procedure.trainer,
        prediction="gaussian" if gaussian else "point", objective="gaussian" if gaussian else "point",
        **({"validation": "objective"} if gaussian else {}))
    for key, value in extra.items():
        if isinstance(value, Mapping):
            defaults[key].update(value)
        else:
            defaults[key] = value
    if gaussian:
        defaults["losses"].update(supervised={"name": "gaussian_nll"},
                                  validation={"name": "gaussian_crps"})
    losses = overrides.get("losses", {})
    if isinstance(losses, Mapping):
        for slot, spec in defaults["losses"].items():
            value = losses.get(slot, spec)
            if isinstance(value, Mapping) and "name" not in value:
                value = dict(value, name=spec["name"])
            selected = loss_selection(value)["name"]
            actual, supported = stage_group(selected), stage_group(spec["name"])
            if actual == supported:
                continue
            if slot == "pretraining":
                stage, role, output = "Reconstruction", "decoder", "sensor_window"
                default = defaults["architectures"][role]
                selection = architectures.get(role, default)
                component = selection.get("name", default) if isinstance(selection, Mapping) else selection
            else:
                stage, role, output = "Regression", "regressor", prediction
                component = selection_name(regressor)
            raise ValueError("{} stage ({}): {} {!r} produces {!r}. Loss {!r} requires {!r} operands. "
                             "This stage requires a {!r} loss".format(
                                 stage, slot, role, component, output, selected, actual, supported))
    if "pretraining" in extra.get("losses", {}):
        defaults["training"]["representation_loss"] = "pretraining"
    else:
        for section, key in (("architectures", "decoder"), ("losses", "pretraining")):
            selections = overrides.get(section, {})
            if isinstance(selections, Mapping) and key in selections:
                raise ValueError("training.protocol 'supervised' has no reconstruction stage for {}.{}".format(
                    section, key))
    return defaults


def _contract(selection, registry, role):
    if isinstance(selection, nn.Module):
        fields = ("output_kind",) if role == "encoder" else ("input_kind", "prediction_kind")
        return type(selection).__name__, tuple(getattr(selection, key, None) for key in fields)
    name, entry = _entry(registry, selection)
    return name, entry[1:]


def _check_contracts(architectures, profile):
    encoder, (representation,) = _contract(architectures["encoder"], ENCODERS, "encoder")
    regressor, (required, prediction) = _contract(architectures["regressor"], REGRESSORS, "regressor")
    if representation != required:
        raise ValueError("Regression stage: encoder {!r} produces {!r}. Regressor {!r} requires {!r}".format(
            encoder, representation, regressor, required))
    if representation != "vector":
        raise ValueError("Regression stage: encoder {!r} and regressor {!r} use {!r}. "
                         "The component predictor requires 'vector'".format(encoder, regressor, representation))
    allowed = GAUSSIAN if profile["prediction"] == "gaussian" else POINT
    if regressor == "bayesian_mlp":
        raise ValueError("Regression stage: regressor 'bayesian_mlp' produces 'normal_column' with "
                         "sampled weights. The modular Gaussian procedure requires a conditional Gaussian "
                         "without weight sampling. Select the weight-posterior preset for this head.")
    if prediction not in allowed:
        raise ValueError("Regression stage: regressor {!r} produces {!r}. The configured objective "
                         "requires {}".format(regressor, prediction, " or ".join(allowed)))
    if "decoder" in architectures:
        decoder, entry = _entry(DECODERS, architectures["decoder"])
        required = entry.input_kind
        if representation != required or not entry.window_reconstruction:
            raise ValueError("Reconstruction stage: encoder {!r} produces {!r}. Decoder {!r} accepts {!r} "
                             "and produces {}. This stage requires (batch, time, channels) sensor windows "
                             "from a vector-to-window decoder ({})".format(
                                 encoder, representation, decoder, required, entry.output,
                                 ", ".join(WINDOW_DECODERS)))


def _encoder_geometry(entry, length, channels):
    parameters = signature(_constructor(entry[0])).parameters
    sizes = dict(input_dim=channels, input_size=channels, in_channels=channels,
                 channels=channels, seq_len=length, input_shape=(length, channels))
    return {key: sizes[key] for key in INPUT_GEOMETRY if key in parameters}


def _decoder_geometry(width, length, channels):
    return dict(latent_dim=width, seq_len=length, output_dim=channels)


def _head_geometry(name, width):
    options = {"input_dim": width}
    if name == "gaussian_mlp":
        options["output_dim"] = 1
    return options


def validate_composition(config):
    """Validate known contracts and constructor options before loading data."""
    arch, profile = config["architectures"], config["training"]
    _check_contracts(arch, profile)
    if profile["fine_tuning"] not in ("joint", "frozen"):
        raise ValueError("Modular training.fine_tuning requires joint or frozen")
    # Configured geometry is checked against the actual input by the builder.
    # Constructor binding here uses placeholders for dimensions only.
    for role, registry, infer in (
        ("encoder", ENCODERS, lambda entry: _encoder_geometry(entry, 32, 8)),
        ("decoder", DECODERS, lambda entry: _decoder_geometry(8, 32, 8)),
    ):
        if role not in arch:
            continue
        name, entry = _entry(registry, arch[role])
        geometry = infer(entry)
        if isinstance(arch[role], Mapping):
            geometry.update({key: value for key, value in arch[role].get("hyperparameters", {}).items()
                             if key in geometry})
        _build(entry, name, arch[role], None, geometry, validate_only=True)
    name = selection_name(arch["regressor"])
    head_geometry = _head_geometry(name, 8)
    if isinstance(arch["regressor"], Mapping):
        # The actual latent width is derived from the encoder at construction.
        options = arch["regressor"].get("hyperparameters", {})
        for key in ("input_dim", "latent_dim", "prev"):
            if key in options:
                head_geometry["input_dim"] = options[key]
    build_regressor(arch["regressor"], validate_only=True, **head_geometry)


def component_predictor(config, data, device, feature_extractor):
    """Build the standard predictor and an optional training-only decoder."""
    arch, profile = config["architectures"], config["training"]
    _check_contracts(arch, profile)
    if "decoder" in arch and data.pretraining is None:
        raise ValueError("Reconstruction stage requires input-only pretraining batches")
    sample = next(iter(data.train))[0]
    if sample.dim() != 3:
        raise ValueError("The component predictor requires (batch, time, channels) windows")
    length, channels = sample.shape[1:]
    if feature_extractor is not None:
        length, channels = feature_extractor.output_shape(length, channels)
    encoder = arch["encoder"]
    geometry = {} if isinstance(encoder, nn.Module) else _encoder_geometry(
        ENCODERS[selection_name(encoder)], length, channels)
    encoder = build_encoder(encoder, **geometry)
    if type(getattr(encoder, "output_size", None)) is not int or encoder.output_size < 1:
        raise ValueError("Regression stage requires an encoder with a positive integer output_size")
    regressor = arch["regressor"]
    if not isinstance(regressor, nn.Module):
        regressor = build_regressor(
            regressor, **_head_geometry(selection_name(regressor), encoder.output_size))
    elif getattr(regressor, "in_features", encoder.output_size) != encoder.output_size:
        raise ValueError("Regression stage: encoder {} produces vectors of width {}. Regressor {} requires {}".format(
            type(encoder).__name__, encoder.output_size, type(regressor).__name__, regressor.in_features))
    model = EncodedRegressor(encoder, regressor, feature_extractor,
                             encoder_name="encoder", regressor_name="regressor")
    options = {}
    if "decoder" in arch:
        decoder = build_decoder(arch["decoder"], **_decoder_geometry(encoder.output_size, length, channels))
        encoder_parameters = tuple(parameter for parameter in encoder.parameters() if parameter.requires_grad)

        def pretraining_parameters(candidate):
            for parameter in encoder_parameters:
                parameter.requires_grad_(True)
            return ParameterSelection((encoder, decoder))(candidate)

        options.update(pretraining_components=decoder, pretraining_parameter_selection=pretraining_parameters)
    return model, options

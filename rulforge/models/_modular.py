"""Resolve and assemble the component predictor through the standard trainer."""
from collections.abc import Mapping
from torch import is_tensor, nn

from rulforge.models.encoded_regressor import EncodedRegressor
from rulforge.models.encoder_readout import _with_encoder_readout
from rulforge.architectures.registry import (
    DECODERS, ENCODERS, REGRESSORS, _build, _entry, _signature,
    build_decoder, build_encoder, build_regressor, require_output, encoder_input_layout, selection_name,
)
from rulforge.losses.registry import loss_selection, stage_group
from rulforge.learning.protocols import PROTOCOLS
from rulforge.training.strategies.fine_tuning.parameter_selection import ParameterSelection


POINT = ("point_column", "point_vector")
GAUSSIAN = ("normal_column",)
WINDOW_DECODERS = tuple(name for name, entry in DECODERS.items() if len(entry) == 6)
INPUT_GEOMETRY = ("input_dim", "input_size", "in_channels", "channels", "seq_len", "input_shape")


class ModelComposition:
    @staticmethod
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

    @staticmethod
    def _contract(selection, registry, role):
        if isinstance(selection, nn.Module):
            fields = ("output_kind",) if role == "encoder" else ("input_kind", "prediction_kind")
            return type(selection).__name__, tuple(getattr(selection, key, None) for key in fields)
        name, entry = _entry(registry, selection)
        return name, entry[1:]

    @staticmethod
    def _check_contracts(architectures, profile):
        encoder, (representation,) = ModelComposition._contract(architectures["encoder"], ENCODERS, "encoder")
        regressor, (required, prediction) = ModelComposition._contract(architectures["regressor"], REGRESSORS, "regressor")
        custom_readout = architectures.get("projector", "original") != "original"
        if not custom_readout and representation != required:
            raise ValueError("Regression stage: encoder {!r} produces {!r}. Regressor {!r} requires {!r}".format(
                encoder, representation, regressor, required))
        if not custom_readout and representation != "vector":
            raise ValueError("Regression stage: encoder {!r} and regressor {!r} use {!r}. "
                             "The component predictor requires 'vector'".format(encoder, regressor, representation))
        if encoder_input_layout(architectures["encoder"]) != "time_major":
            raise ValueError("Regression stage: encoder {!r} requires a window layout adapter. "
                             "The modular experiment supplies (batch, time, channels) windows".format(encoder))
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
            _, required, output, _, _, *reconstruction = entry
            if representation != required or not reconstruction:
                raise ValueError("Reconstruction stage: encoder {!r} produces {!r}. Decoder {!r} accepts {!r} "
                                 "and produces {}. This stage requires (batch, time, channels) sensor windows "
                                 "from a vector-to-window decoder ({})".format(
                                     encoder, representation, decoder, required, output,
                                     ", ".join(WINDOW_DECODERS)))

    @staticmethod
    def _encoder_geometry(entry, length, channels):
        parameters = _signature(entry[0]).parameters
        sizes = dict(input_dim=channels, input_size=channels, in_channels=channels,
                     channels=channels, seq_len=length, input_shape=(length, channels))
        return {key: sizes[key] for key in INPUT_GEOMETRY if key in parameters}

    @staticmethod
    def _decoder_geometry(width, length, channels):
        return dict(latent_dim=width, seq_len=length, output_dim=channels)

    @staticmethod
    def _head_geometry(name, width):
        options = {"input_dim": width}
        if name == "gaussian_mlp":
            options["output_dim"] = 1
        return options

    @staticmethod
    def validate_composition(config):
        """Validate known contracts and constructor options before loading data."""
        arch, profile = config["architectures"], config["training"]
        ModelComposition._check_contracts(arch, profile)
        if profile["fine_tuning"] not in ("joint", "frozen"):
            raise ValueError("Modular training.fine_tuning requires joint or frozen")
        # Configured geometry is checked against the actual input by the builder.
        # Constructor binding here uses placeholders for dimensions only.
        for role, registry, infer in (
            ("encoder", ENCODERS, lambda entry: ModelComposition._encoder_geometry(entry, 32, 8)),
            ("decoder", DECODERS, lambda entry: ModelComposition._decoder_geometry(8, 32, 8)),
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
        head_geometry = ModelComposition._head_geometry(name, 8)
        if isinstance(arch["regressor"], Mapping):
            # The actual latent width is derived from the encoder at construction.
            options = arch["regressor"].get("hyperparameters", {})
            for key in ("input_dim", "latent_dim", "prev"):
                if key in options:
                    head_geometry["input_dim"] = options[key]
        build_regressor(arch["regressor"], validate_only=True, **head_geometry)

    @staticmethod
    def component_predictor(config, data, device, feature_extractor):
        """Build the standard predictor and an optional training-only decoder."""
        arch, profile = config["architectures"], config["training"]
        ModelComposition._check_contracts(arch, profile)
        if profile["protocol"] == "window_reconstruction" and (
                "decoder" not in arch or data.pretraining is None):
            raise ValueError("Reconstruction stage requires a decoder and input-only pretraining batches")
        batch = next(iter(data.train), None)
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("Regression stage requires labelled (window, RUL) batches")
        sample, labels = batch
        if not is_tensor(sample) or sample.dim() != 3:
            raise ValueError("The component predictor requires (batch, time, channels) windows")
        if not is_tensor(labels) or labels.numel() != sample.shape[0]:
            raise ValueError("Regression stage requires one RUL target per sensor window")
        length, channels = sample.shape[1:]
        if feature_extractor is not None:
            length, channels = feature_extractor.output_shape(length, channels)
        encoder = arch["encoder"]
        geometry = {} if isinstance(encoder, nn.Module) else ModelComposition._encoder_geometry(
            ENCODERS[selection_name(encoder)], length, channels)
        encoder = build_encoder(encoder, **geometry)
        if type(getattr(encoder, "output_size", None)) is not int or encoder.output_size < 1:
            raise ValueError("Regression stage requires an encoder with a positive integer output_size")
        prediction_encoder = _with_encoder_readout(encoder, arch.get("projector", "original"))
        require_output(prediction_encoder, "vector")
        regressor = arch["regressor"]
        geometry = (dict(input_dim=prediction_encoder.output_size) if isinstance(regressor, nn.Module)
                    else ModelComposition._head_geometry(selection_name(regressor), prediction_encoder.output_size))
        regressor = build_regressor(regressor, input_kind="vector", **geometry)
        model = EncodedRegressor(prediction_encoder, regressor, feature_extractor,
                                 encoder_name="encoder", regressor_name="regressor")
        options = {}
        if "decoder" in arch:
            decoder = build_decoder(arch["decoder"], input_kind=encoder.output_kind,
                                    **ModelComposition._decoder_geometry(encoder.output_size, length, channels))
            encoder_parameters = tuple(parameter for parameter in encoder.parameters() if parameter.requires_grad)

            def pretraining_parameters(candidate):
                for parameter in encoder_parameters:
                    parameter.requires_grad_(True)
                return ParameterSelection((encoder, decoder))(candidate)

            options.update(pretraining_components=decoder, pretraining_parameter_selection=pretraining_parameters)
        return model, options


modular_defaults = ModelComposition.modular_defaults
_check_contracts = ModelComposition._check_contracts
validate_composition = ModelComposition.validate_composition
component_predictor = ModelComposition.component_predictor

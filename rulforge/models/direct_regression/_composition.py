"""Build an encoder and readout from a model preset.

Source revision 1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc.
See reports/ceruleo_integration.md and third_party/licenses/CeRULEo-MIT.txt.
"""

from collections.abc import Mapping

from rulforge.models.encoded_regressor import EncodedRegressor
from rulforge.models.encoder_readout import _with_encoder_readout
from rulforge.architectures.registry import build_encoder, build_regressor, require_output, selection_name
from rulforge.configs.model_configuration import load_config


class PresetComposition:
    @staticmethod
    def _selection(config, role, selection, **overrides):
        preset = config["architectures"][role]
        name = selection_name(preset)
        options = dict(preset.get("hyperparameters", {}), **overrides) if isinstance(preset, Mapping) else overrides
        return (name if selection is None else selection), (name, options)

    @staticmethod
    def _components(method, input_shape, encoder, regressor, architecture,
                    *, projector="original"):
        config = load_config(method)
        encoder, defaults = PresetComposition._selection(config, "encoder", encoder, **dict(config["architecture"], **architecture))
        encoder = build_encoder(encoder, defaults=defaults, input_shape=input_shape)
        encoder = _with_encoder_readout(encoder, projector)
        require_output(encoder, "vector")
        regressor, defaults = PresetComposition._selection(config, "regressor", regressor)
        regressor = build_regressor(
            regressor, input_kind="vector", prediction_kind="point_column",
            defaults=defaults, input_dim=encoder.output_size,
        )
        return encoder, regressor

    @staticmethod
    def _compose(encoder, regressor, feature_extractor):
        return EncodedRegressor(
            encoder, regressor, feature_extractor, encoder_name="encoder", regressor_name="regressor",
        )

    @staticmethod
    def _preset_regressor(input_shape, *, preset, feature_extractor=None, encoder=None,
                             regressor=None, projector="original", **architecture):
        """Compose the encoder and head selected by a configured preset."""
        components = PresetComposition._components(
            preset, input_shape, encoder, regressor, architecture,
            projector=projector,
        )
        return PresetComposition._compose(*components, feature_extractor)


_selection = PresetComposition._selection
_components = PresetComposition._components
_compose = PresetComposition._compose
_preset_regressor = PresetComposition._preset_regressor


def _initialize_catalog_regressor(config, data, device, feature_extractor, network, preset):
    sample = next(iter(data.train))[0]
    if sample.dim() != 3:
        raise ValueError("CeRULEo methods require windows shaped (batch, time, channels)")
    shape = tuple(sample.shape[1:])
    if feature_extractor is not None:
        shape = feature_extractor.output_shape(*shape)
    selections = config["architectures"]
    return network(
        input_shape=shape, feature_extractor=feature_extractor,
        encoder=selections["encoder"], regressor=selections["regressor"],
        projector=selections.get("projector", "original"), **preset, **config["architecture"]), {}

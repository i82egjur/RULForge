"""Compose the registered encoder and scalar readout for a direct preset."""

from collections.abc import Mapping

from rulforge.components._registry import build_encoder, build_regressor, require_output, selection_name
from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.generic.encoder_readout import _with_encoder_readout
from rulforge.configs import load_config


def _selection(config, role, selection, **overrides):
    preset = config["architectures"][role]
    name = selection_name(preset)
    options = dict(preset.get("hyperparameters", {}), **overrides) if isinstance(preset, Mapping) else overrides
    return (name if selection is None else selection), (name, options)


class _PresetRegressor(EncodedRegressor):
    """Build the two network components using dimensions supplied by the recipe."""

    def __init__(self, input_shape, *, encoder=None, projector="original", regressor=None,
                 feature_extractor=None, **architecture):
        config = load_config(self._preset)
        encoder, defaults = _selection(config, "encoder", encoder,
                                       **dict(config["architecture"], **architecture))
        encoder = build_encoder(encoder, defaults=defaults, input_shape=input_shape)
        encoder = _with_encoder_readout(encoder, projector)
        require_output(encoder, "vector")
        regressor, defaults = _selection(config, "regressor", regressor)
        regressor = build_regressor(regressor, input_kind="vector", prediction_kind="point_column",
                                    defaults=defaults, input_dim=encoder.output_size)
        super().__init__(encoder, regressor, feature_extractor,
                         encoder_name="encoder", regressor_name="regressor")

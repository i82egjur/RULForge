"""Inception temporal convolutions with a scalar readout."""

from .._composition import _PresetRegressor


class InceptionTime(_PresetRegressor):
    """Inception temporal convolutions with a scalar readout."""

    _preset = 'InceptionTime'

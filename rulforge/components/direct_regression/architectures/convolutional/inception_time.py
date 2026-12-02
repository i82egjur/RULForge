"""Inception temporal convolutions with a scalar readout."""

from .._composition import _PresetRegressor


class InceptionTime(_PresetRegressor):
    """Inception temporal convolutions with a scalar readout.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) window shape after optional feature extraction.
    encoder : str, mapping, torch.nn.Module or None
        Encoder override. None selects the packaged encoder.
    projector : str, mapping, torch.nn.Module, sequence or None
        Transform encoder output to the vector consumed by the point head.
    regressor : str, mapping, torch.nn.Module or None
        Point-column head override. None selects the packaged head.
    feature_extractor : torch.nn.Module or None
        Optional transformation from raw to effective sensor windows.
    architecture : dict
        Keyword overrides for the architecture preset.
    """

    _preset = 'InceptionTime'

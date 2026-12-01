from torch import nn

from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.generic.encoder_readout import (
    _select_projector,
    _with_encoder_readout,
)
from rulforge.components._registry import build_encoder, build_regressor, require_output


class LSTM(EncodedRegressor):
    """Predict scalar RUL from stacked LSTM features.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    hidden_size1 : int
        Width of the first recurrent block. Default is ``32``.
    hidden_size2 : int
        Width of the second recurrent block. Default is ``64``.
    dense_size1 : int or None
        Width of the corresponding hidden layer. Default is ``32``.
    dense_size2 : int or None
        Width of the corresponding hidden layer. Default is ``16``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    sigmoid : bool
        Apply a sigmoid to the scalar head output. Default is ``False``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    encoder, regressor : torch.nn.Module, str or mapping, optional
        Supply a compatible component or use the preset.
    projector : str, mapping, torch.nn.Module, sequence or None
        Ordered transformations of raw encoder features. Defaults to 'original'.
        None and an empty sequence pass the raw features to the regressor.
    """
    def __init__(self, input_size, hidden_size1=32, hidden_size2=64,
                 dense_size1=32, dense_size2=16, dropout=0.2,
                 feature_extractor=None, sigmoid=False, selections=None, *,
                 encoder=None, projector="original", regressor=None):
        """See the class documentation for initialization parameters."""
        selections = selections or {}
        selection = selections.get("encoder", "stacked_lstm") if encoder is None else encoder
        extractor = feature_extractor if isinstance(selection, nn.Module) else None
        channels = extractor.output_channels(input_size) if extractor is not None else input_size
        encoder = build_encoder(
            selection, input_dim=channels, feature_extractor=None if isinstance(selection, nn.Module) else feature_extractor,
            defaults=("stacked_lstm", dict(hidden_sizes=(hidden_size1, hidden_size2), dropout=dropout)))
        encoder = _with_encoder_readout(encoder, _select_projector(selections, projector))
        regressor = selections.get("regressor", "recurrent_mlp") if regressor is None else regressor
        if regressor == "recurrent_mlp":
            require_output(encoder, "vector")
        regressor = build_regressor(
            regressor, input_dim=encoder.output_size,
            input_kind=encoder.output_kind, prediction_kind="point_vector",
            defaults=("recurrent_mlp", dict(hidden_dims=(dense_size1, dense_size2), input_dropout=dropout,
                                           dropout=dropout, output_activation="sigmoid" if sigmoid else None)))
        super().__init__(encoder, regressor, extractor, encoder_name="encoder", regressor_name="regressor")


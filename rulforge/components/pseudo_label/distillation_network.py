from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.generic.encoder_readout import _with_encoder_readout
from rulforge.components._registry import build_encoder, build_regressor, require_output


class DistillationRegressor(EncodedRegressor):
    """Compose a configurable recurrent encoder and point readout.

    Parameters
    ----------
    input_dim : int
        Number of raw input channels.
    hidden_dim : int
        Hidden width of the default LSTM.
    num_layers : int
        Depth of the default LSTM stack.
    feature_extractor : torch.nn.Module or None
        Optional transformation applied before encoding.
    encoder : str, mapping, torch.nn.Module or None
        Encoder override. None selects the LSTM.
    regressor : str, mapping, torch.nn.Module or None
        Point-column head override.
    dense_dim : int or None
        Width of the optional hidden layer in the default head.
    encoder_name : str
        Submodule prefix for encoder keys in the state dictionary.
    projector : str, mapping, torch.nn.Module, sequence or None
        Convert encoder output into a vector for the regression head.

    Notes
    -----
    Forward accepts floating windows shaped (batch, time, input_dim). The
    default readout returns (batch, 1) with one point RUL estimate per window.
    The inherited return_input option also includes the effective window.
    """

    def __init__(self, input_dim, hidden_dim=32, num_layers=2, feature_extractor=None,
                 encoder=None, regressor=None, dense_dim=None, encoder_name="lstm_inc", *,
                 projector="original"):
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        encoder = build_encoder(encoder or "lstm", input_dim=input_dim,
                                defaults=("lstm", dict(hidden_dim=hidden_dim, num_layers=num_layers)))
        encoder = _with_encoder_readout(encoder, projector)
        require_output(encoder, "vector")
        head, options = "linear", {}
        if dense_dim is not None:
            head, options = "dense_column", dict(hidden_dims=(dense_dim,), inplace=False)
        regressor = build_regressor(regressor or head, input_dim=encoder.output_size,
                                    input_kind="vector", prediction_kind="point_column",
                                    defaults=(head, options))
        super().__init__(encoder, regressor, feature_extractor,
                         encoder_name=encoder_name, regressor_name="regressor")

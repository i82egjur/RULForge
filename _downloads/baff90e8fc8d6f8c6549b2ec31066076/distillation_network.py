from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.generic.encoder_readout import _with_encoder_readout
from rulforge.components._registry import build_encoder, build_regressor, require_output


class DistillationRegressor(EncodedRegressor):
    """Compose a configurable recurrent encoder and point readout."""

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

"""Compose vector encoders and point readouts for recurrent RUL.

Notes
-----
**contrastive-enhanced**

The contrastive-enhanced preset uses the relational training plan. Anchor
warmup and pairwise refinement retain Huber and Fisher terms. Start with
ordered floating sensor windows (windows, time, channels), grouped by
trajectory. Window pairs or tuplets retain the trajectory identity and temporal
or label gaps used by the objective. Warm up point predictions on labelled
anchors, then combine the downstream prediction objective with temporal pair
matching and Fisher-weighted regularization.

The default components are model=recurrent_rul, encoder=stacked_lstm,
regressor=recurrent_mlp. The configured loss slots are supervised=mse,
validation=rmse, pretraining=mse, pretraining_validation=rmse, fisher=mse,
pair=smooth_l1, regularization=ewc. Prediction returns a deterministic point
vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

Base preset options

* ``alpha_A`` (float, default 39.204837121196036)
  Weight of the supervised anchor loss during pair refinement.
* ``target_ratio`` (float, default 0.325181070197332)
  Target relative scale for the Fisher penalty at its first update.
* ``ewc_clip`` (list of float, default [0.1, 2000.0])
  Lower and upper bounds for the calibrated Fisher penalty weight.

**lstm**

The lstm preset uses the supervised training plan. Stacked recurrent layers
with a dense RUL readout and MSE. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Fit the stacked LSTM and
dense readout jointly using point MSE, selecting weights with validation RMSE.

The default components are model=recurrent_rul, encoder=stacked_lstm,
regressor=recurrent_mlp. The configured loss slots are supervised=mse,
validation=rmse. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.
"""
from rulforge.architectures.compositions import EncodedRegressor

from rulforge.architectures.registry import build_encoder, build_regressor, require_output


class RecurrentRUL(EncodedRegressor):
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
    """
    def __init__(self, input_size, hidden_size1=32, hidden_size2=64,
                 dense_size1=32, dense_size2=16, dropout=0.2,
                 feature_extractor=None, sigmoid=False, selections=None):
        """See the class documentation for initialization parameters."""
        selections = selections or {}
        encoder = build_encoder(
            selections.get("encoder", "stacked_lstm"), input_dim=input_size,
            feature_extractor=feature_extractor,
            defaults=("stacked_lstm", dict(hidden_sizes=(hidden_size1, hidden_size2), dropout=dropout)))
        require_output(encoder, "vector")
        regressor = build_regressor(
            selections.get("regressor", "recurrent_mlp"), input_dim=encoder.output_size,
            input_kind="vector", prediction_kind="point_vector",
            defaults=("recurrent_mlp", dict(dense_size1=dense_size1, dense_size2=dense_size2,
                                           dropout=dropout, sigmoid=sigmoid)))
        super().__init__(encoder, regressor, encoder_name="encoder", regressor_name="regressor")

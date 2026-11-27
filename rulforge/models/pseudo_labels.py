"""Shared recurrent architecture for distillation teachers and students.

Notes
-----
**statistical-pseudo-labels**

The statistical-pseudo-labels preset uses the supervised training plan.
Independent recurrent teacher and student with distillation and RUL loss. Start
with ordered floating sensor windows (windows, time, channels), grouped by
trajectory. Fit a teacher on labelled RUL, then update the student with
regression and teacher distillation losses.

The default components are teacher=teacher, student=student,
teacher_encoder=last_state_lstm, teacher_regressor=dense_column,
encoder=last_state_lstm, regressor=linear. The configured loss slots are
teacher=mse, supervised=mse, distillation=mse. Prediction returns a
deterministic point vector (observations,) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

Base preset options

* ``alpha`` (float, default 0.5)
  Weight of distillation, with 1 - alpha weighting observed labels.
"""
from rulforge.architectures.compositions import EncodedRegressor
from rulforge.architectures.registry import build_encoder, build_regressor, require_output


def _recurrent_readout(input_dim, feature_extractor, encoder, regressor, encoder_options,
                       head, head_options):
    if feature_extractor is not None:
        input_dim = feature_extractor.output_channels(input_dim)
    encoder = build_encoder(encoder or "last_state_lstm", input_dim=input_dim,
                            defaults=("last_state_lstm", encoder_options))
    require_output(encoder, "vector")
    regressor = build_regressor(regressor or head, input_dim=encoder.output_size,
                                input_kind="vector", prediction_kind="point_column",
                                defaults=(head, head_options))
    return encoder, regressor


class TeacherModel(EncodedRegressor):
    """Generate point RUL predictions with the recurrent teacher.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``64``.
    num_layers : int
        Number of stacked layers or blocks. Default is ``4``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    encoder : str or mapping or None
        Registered compatible encoder selection. None uses the model default.
        Default is ``None``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    dense_dim : int or None
        Width of the corresponding hidden layer. Default is ``32``.
    """
    def __init__(self, input_dim, hidden_dim=64, num_layers=4, feature_extractor=None,
                 encoder=None, regressor=None, dense_dim=32):
        """See the class documentation for initialization parameters."""
        encoder, regressor = _recurrent_readout(
            input_dim, feature_extractor, encoder, regressor,
            dict(hidden_dim=hidden_dim, num_layers=num_layers), "dense_column",
            dict(hidden_dims=(dense_dim,), inplace=False))
        super().__init__(encoder, regressor, feature_extractor, encoder_name="lstm", regressor_name="regressor")

    def forward(self, x, return_input=False):
        """Predict the teacher's point RUL and optionally return its prepared input.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        return_input : bool
            Include the effective input after any feature extraction. Default is
            ``False``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Point RUL column (batch, 1), optionally with the prepared feature
            sequence.
        """
        return super().forward(x, return_input=return_input)


class StudentModel(EncodedRegressor):
    """Fit a smaller recurrent RUL predictor to true and distilled targets.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``32``.
    num_layers : int
        Number of stacked layers or blocks. Default is ``2``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    encoder : str or mapping or None
        Registered compatible encoder selection. None uses the model default.
        Default is ``None``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, input_dim, hidden_dim=32, num_layers=2, feature_extractor=None,
                 encoder=None, regressor=None):
        """See the class documentation for initialization parameters."""
        encoder, regressor = _recurrent_readout(
            input_dim, feature_extractor, encoder, regressor,
            dict(hidden_dim=hidden_dim, num_layers=num_layers), "linear", {})
        super().__init__(encoder, regressor, feature_extractor, encoder_name="lstm_inc", regressor_name="regressor")

    def forward(self, x, extracted=False):
        """Predict the student's point RUL.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.

        Returns
        -------
        torch.Tensor
            Point RUL column of shape (batch, 1).
        """
        return super().forward(x, extracted=extracted)

"""Trajectory ranking and transport with an attention-based RUL model.

Notes
-----
**proposal**

The proposal preset uses the relational training plan. Uses tuple ranking,
censored conditional Sinkhorn and progressive fine-tuning. Full training
requires three distinct trajectories. Start with ordered floating sensor
windows (windows, time, channels), grouped by trajectory. Window pairs or
tuplets retain the trajectory identity and temporal or label gaps used by the
objective. Full training requires three distinct trajectories. Fit an initial
RUL model by supervised MSE. Pretrain a ranking scorer with chronological
tuplets and conditional transport using initial-model outputs as RUL
coordinates. Fine-tune with progressive encoder release and restore the initial
checkpoint if validation worsens.

The default components are model=ranking_rul, encoder=ranking_lstm,
regressor=dense_column, ranking_head=dense_column. The configured loss slots
are supervised=mse, validation=rmse, pretraining=proposal_ranking,
pretraining_validation=proposal_ranking, transport=sinkhorn, finetuning=mse.
Prediction returns a deterministic point vector (observations,) in dataset RUL
units. The named preset and dataset determine architecture geometry, training
options and which component substitutions are accepted. Inspect the resolved
settings with :func:`rulforge.load_config`.

Base preset options

* ``ranking_pairs.size`` (int, default 5)
  Number of observations per tuplet, at least two.
* ``ranking_pairs.count`` (int, default 10)
  Positive number of sampled tuplets per trajectory group.
* ``sinkhorn_blur`` (float, default 0.05)
  Positive scale whose square gives entropic regularization.
"""
import torch
import torch.nn as nn

from rulforge.architectures.encoders.ranking import RankingAttentionEncoder
from rulforge.architectures.registry import build_regressor


class RankingWrapper(nn.Module):
    """Score the embedding returned by the proposal encoder.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """

    def __init__(self, encoder, regressor=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = encoder
        enc_dim = encoder.output_size
        self.scorer = build_regressor(
            regressor or "dense_column", input_dim=enc_dim, input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(enc_dim,), inplace=False)))

    def forward(self, x: torch.Tensor, extracted=False):
        """Score an encoded window for the pretraining ranking objective.

        Parameters
        ----------
        x : torch.Tensor
            Floating windows (batch, time, channels) for the ranking encoder.
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Scalar score column (batch, 1) and the pooled embedding (batch,
            features).
        """
        _, embedding = self.encoder(x, extracted=True) if extracted else self.encoder(x)
        return self.scorer(embedding), embedding


class RankingRUL(nn.Module):
    """Predict RUL from the feature and temporal attention representation.

    Parameters
    ----------
    encoder : RankingAttentionEncoder
        Encoder whose output shape and kind must match the downstream
        component.
    emb_dim : int
        Width of the embedding.
    hidden_dim : int
        Width of the hidden representation. Default is ``64``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.3``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, encoder: RankingAttentionEncoder, emb_dim, hidden_dim=64,
                 dropout=0.3, regressor=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = encoder
        self.emb_dim = emb_dim
        self.ln = nn.LayerNorm(emb_dim)
        self.regressor = build_regressor(
            regressor or "dense_column", input_dim=emb_dim, input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(hidden_dim, hidden_dim), dropout=dropout, inplace=False)))

    def forward(self, x, extracted=False):
        """Predict RUL from the pooled degradation representation.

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
        tuple
            Normalized RUL vector of shape (batch,) and a legacy None placeholder.
        """
        prediction, _ = self.predict_with_representation(x, extracted)
        return prediction, None

    def predict_with_representation(self, x, extracted=False):
        """Return the forecast and the representation used for prediction.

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
        tuple of torch.Tensor
            Normalized RUL (batch,) and attention-pooled representation (batch,
            features).
        """
        _, context = self.encoder(x, extracted=True) if extracted else self.encoder(x)
        context = self.ln(context)
        return self.regressor(context).squeeze(-1), context

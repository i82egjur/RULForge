"""Masked temporal pooling and RUL regression over a sequence encoder.

Notes
-----
**temporal_legacy_experimental**

The temporal_legacy_experimental preset uses the relational training plan.
BiLSTM with signed displacement pretraining and a deterministic RUL head. Start
with ordered floating sensor windows (windows, time, channels), grouped by
trajectory. Window pairs or tuplets retain the trajectory identity and temporal
or label gaps used by the objective. Pretrain with CRPS over signed contrastive
displacements, then fit the temporal pooling readout by point MSE.

The default components are model=temporal_pooling_rul,
encoder=bidirectional_lstm, regressor=dense_column. The configured loss slots
are supervised=mse, validation=rmse, pretraining=temporal_pairwise_crps,
pretraining_validation=temporal_pairwise_crps. Prediction returns a
deterministic point vector (observations,) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.
"""
import torch
from torch import nn

from rulforge.architectures.registry import build_regressor


class TemporalPoolingRUL(nn.Module):
    """Pool temporal embeddings into a deterministic RUL prediction.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    emb_dim : int or None
        Width of the embedding. Default is ``None``.
    hidden_dim : int
        Width of the hidden representation. Default is ``64``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    pooling : {'mean', 'last', 'max'}
        Reduction used to produce one vector per sequence. Default is
        ``'mean'``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, encoder, emb_dim=None, hidden_dim=64, dropout=0.1,
                 pooling="mean", regressor=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        if pooling not in ("mean", "last", "max"):
            raise ValueError("Unknown temporal pooling: " + pooling)
        self.encoder = encoder
        self.proj = nn.Linear(encoder.enc_dim, emb_dim) if emb_dim is not None else None
        self.emb_dim = encoder.enc_dim if emb_dim is None else emb_dim
        self.pooling = pooling
        self.post_ln = nn.LayerNorm(self.emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.regressor = build_regressor(
            regressor or "dense_column", input_dim=self.emb_dim,
            input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(hidden_dim,), dropout=dropout, inplace=False)))

    def _pool(self, sequence, padding_mask):
        if self.pooling == "mean":
            if padding_mask is None:
                return sequence.mean(dim=1)
            valid = (padding_mask == 0).float().unsqueeze(-1)
            return (sequence * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        if self.pooling == "last":
            if padding_mask is None:
                return sequence[:, -1]
            positions = torch.arange(sequence.size(1), device=sequence.device)
            last = ((padding_mask == 0).long() * positions).max(dim=1)[0]
            index = last.view(-1, 1, 1).expand(-1, 1, sequence.size(2))
            return sequence.gather(1, index).squeeze(1)
        if padding_mask is not None:
            sequence = sequence.masked_fill(padding_mask.unsqueeze(-1), float("-inf"))
        return sequence.max(dim=1)[0]

    def forward(self, seqs, key_padding_mask=None):
        """Pool the sequence and return one point prediction per window.

        Parameters
        ----------
        seqs : torch.Tensor
            Floating input windows of shape (batch, time, channels).
        key_padding_mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time), with true at padded
            positions. Default is ``None``.

        Returns
        -------
        torch.Tensor
            Normalized point estimates of shape (batch,).
        """
        return self.predict_with_representation(seqs, key_padding_mask)[0]

    def predict_with_representation(self, seqs, key_padding_mask=None):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        seqs : torch.Tensor
            Floating input windows of shape (batch, time, channels).
        key_padding_mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time), with true at padded
            positions. Default is ``None``.

        Returns
        -------
        tuple
            Prediction and the corresponding readout representation, with the batch
            axis first.
        """
        sequence, _ = self.encoder.sequence(seqs)
        if self.proj is not None:
            sequence = self.proj(sequence)
        if key_padding_mask is None:
            key_padding_mask = seqs.abs().sum(dim=-1) == 0
        if self.encoder.feature_extractor is not None:
            key_padding_mask = self.encoder.feature_extractor.patch_padding_mask(key_padding_mask)
        context = self.post_ln(self.dropout(self._pool(sequence, key_padding_mask)))
        return self.regressor(context).squeeze(-1), context

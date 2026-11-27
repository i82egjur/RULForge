"""Feature and temporal attention for degradation ranking."""
import torch
from torch import nn

from rulforge.architectures.components.attention import SelfConcatAttentionForSeq, AdditiveAttentionForSeq


class RankingAttentionEncoder(nn.Module):
    """Combine feature and temporal attention on a recurrent sequence.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    seq_len : int
        Number of time steps expected per sequence.
    embbedded_dim : int
        Width of the embedding. Default is ``32``.
    hidden_size1 : int
        Width of the first recurrent block. Default is ``64``.
    hidden_size2 : int
        Width of the second recurrent block. Default is ``32``.
    att_time_size : int
        Hidden width of the corresponding attention scorer. Default is ``32``.
    att_feat_size : int
        Hidden width of the corresponding attention scorer. Default is ``4``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    """

    def __init__(self,
                 input_dim: int, seq_len, embbedded_dim=32,
                 hidden_size1: int = 64,
                 hidden_size2: int = 32,
                 att_time_size: int = 32,
                 att_feat_size: int = 4,
                 dropout: float = 0.1, feature_extractor=None):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.feature_extractor = feature_extractor
        input_size = input_dim
        if feature_extractor is not None:
            seq_len, input_size = feature_extractor.output_shape(seq_len, input_dim)
        if embbedded_dim != hidden_size2:
            raise ValueError("Ranking attention requires embbedded_dim to equal hidden_size2")
        self.output_size = embbedded_dim
        self.enc_dim = hidden_size2 * 2
        self.norm = nn.LayerNorm(input_size)

        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size1,
            num_layers=1,
            batch_first=True
        )
        self.mid_norm = nn.LayerNorm(hidden_size1)

        self.lstm2 = nn.LSTM(
            input_size=hidden_size1,
            hidden_size=hidden_size2,
            num_layers=1,
            batch_first=True
        )

        self.feature_attention = SelfConcatAttentionForSeq(
            input_size=embbedded_dim,
            attention_size=att_feat_size
        )

        self.temporal_attention = AdditiveAttentionForSeq(
            num_hidden=embbedded_dim,
            attention_size=att_time_size,
            seq_len=seq_len
        )

        self.proj = nn.Sequential(
            nn.Linear(embbedded_dim*2, embbedded_dim*2),
            nn.ReLU(),
            nn.Linear(embbedded_dim*2, embbedded_dim)
        )
        self.dropout = nn.Dropout(p=dropout)

    def prepare_input(self, x):
        """Apply feature extraction and input preparation.

        Parameters
        ----------
        x : torch.Tensor
            Floating-point input to this layer.
        """
        return self.feature_extractor(x) if self.feature_extractor is not None else x

    def forward(self, x: torch.Tensor, extracted=False):
        """Return the recurrent sequence and its attention-pooled representation.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). If extracted
            is true, provide the already prepared representation.
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Recurrent sequence (batch, time, features) and pooled representation
            (batch, embedding).
        """
        if not extracted:
            x = self.prepare_input(x)
        out, _ = self.lstm1(self.norm(x))
        out = self.dropout(self.mid_norm(out))
        sequence, (hidden, _) = self.lstm2(out)
        sequence = self.dropout(sequence)
        features, _ = self.feature_attention(sequence, sequence, sequence)
        time, _ = self.temporal_attention(sequence, hidden[-1].unsqueeze(0))
        context = torch.cat((time.squeeze(1), features.squeeze(1)), dim=-1)
        return sequence, self.proj(self.dropout(context))

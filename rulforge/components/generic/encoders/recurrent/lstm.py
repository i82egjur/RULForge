"""Recurrent encoders for deterministic RUL and contrastive learning."""

from torch import nn

from rulforge.components.generic.projectors.last_state import LastState
from rulforge.components.generic.projectors.last_step import LastStep
from rulforge.components.generic.projectors.dense_layer import DenseProjection
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.native_lstm import native_lstm as _native_lstm


class LSTMEncoder(BaseEncoder):
    """Native LSTM with configurable readout of the sequence or final state.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    num_layers : int
        Number of stacked layers or blocks.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.0``.
    bidirectional : bool
        Process the sequence both forward and backward when enabled. Default is
        ``False``.
    normalize : bool
        Enable normalization for this component. Default is ``False``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    readout : {'last', 'hidden', 'state', 'sequence'}
        Select the last output, last hidden state, complete Torch LSTM result,
        or complete sequence. A bidirectional vector readout concatenates terminal states
        from both directions. Default is ``'last'``.
    projection_dim : int or None
        Width of the projection, if specified. Default is ``None``.
    """

    output_kind = 'vector'
    feature_kind = 'lstm_state'
    _readout_kinds = {"state": "lstm_state", "sequence": "sequence", "last": "vector", "hidden": "vector"}

    def __init__(self, input_dim, hidden_dim=32, num_layers=2, dropout=0.,
                 bidirectional=False, normalize=False, feature_extractor=None,
                 readout="last", projection_dim=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.feature_size = self.enc_dim = hidden_dim * (2 if bidirectional else 1)
        if readout not in self._readout_kinds:
            raise ValueError("Unknown LSTM readout {!r}".format(readout))
        self.output_size = (projection_dim if projection_dim is not None and readout in ("last", "hidden")
                            else self.enc_dim)
        self.norm = nn.LayerNorm(input_dim) if normalize else None
        self.readout = readout
        self.output_kind = self._readout_kinds[readout]
        if readout == "sequence":
            self.feature_kind = "sequence"
        self.lstm = LSTMEncoder._native_lstm(input_dim, hidden_dim, num_layers, dropout, bidirectional)
        self.aggregator = LastState(bidirectional) if bidirectional or readout == "hidden" else LastStep()
        self.head = None
        if projection_dim is not None:
            self.head = DenseProjection(
                self.enc_dim, projection_dim, (hidden_dim,), activation="selu", inplace=True,
            )

    def encode_recurrent(self, x):
        """Return the complete LSTM sequence and (hidden, cell) states.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels).

        Returns
        -------
        tuple
            Batch-first sequence and tuple of stacked hidden and cell states.
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
            if self.norm is not None:
                x = self.norm(x)
        return self.lstm(x)

    def encode_features(self, x):
        """Return the native state tuple, or its sequence in sequence mode.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor or tuple
            Batch-first sequence in sequence mode, or the native recurrent result.
        """
        encoded = self.encode_recurrent(x)
        return encoded[0] if self.readout == "sequence" else encoded

    def sequence(self, x):
        """Compute the full recurrent output sequence.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).

        Returns
        -------
        tuple of torch.Tensor
            Full recurrent output (batch, time, recurrent_features) and terminal
            embedding (batch, recurrent_features).
        """
        encoded = self.encode_recurrent(x)
        return encoded[0], self.aggregator(encoded)

    def forward(self, x):
        """Run the sequence encoder and apply the selected readout.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor or tuple
            Batched terminal embedding, optionally projected. State mode returns
            the sequence and the pair of layer-wise hidden and cell states.
        """
        if self.readout in ("state", "sequence"):
            return self.encode_features(x)
        _, latent = self.sequence(x)
        return self.head(latent) if self.head is not None else latent

    _native_lstm = staticmethod(_native_lstm)


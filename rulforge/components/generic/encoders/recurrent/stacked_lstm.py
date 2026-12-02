from torch import nn
from rulforge.components.generic.projectors.last_step import LastStep
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.native_lstm import native_lstm, run_lstm_stack


class StackedLSTM(BaseEncoder):
    """Separate LSTM layers with optional dropout between their outputs.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_sizes : sequence of int or None
        Widths of successive hidden layers. Default is ``(32, 64)``.
    dropout : float or sequence of float
        Shared dropout probability or one probability per recurrent layer output.
        The final layer's probability is used when dropout_last is true.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    normalize : bool
        Enable normalization for this component. Default is ``True``.
    dropout_last : bool
        Apply dropout after the last hidden layer as well. Default is
        ``False``.
    readout : {'last', 'sequence'}
        Return a (B, D) last-step vector or the full (B, T, D) sequence.
    """

    output_kind = 'vector'
    feature_kind = 'sequence'
    _readout_kinds = {"last": "vector", "sequence": "sequence"}

    def __init__(self, input_dim, hidden_sizes=(32, 64), dropout=0.2,
                 feature_extractor=None, normalize=True, dropout_last=False, *, readout="last"):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.norm = nn.LayerNorm(input_dim) if normalize else None
        self.layers = nn.ModuleList()
        width = input_dim
        for hidden in hidden_sizes:
            self.layers.append(native_lstm(width, hidden))
            width = hidden
        if isinstance(dropout, (tuple, list)):
            if len(dropout) != len(self.layers) or (dropout_last and not dropout):
                raise ValueError("Provide one dropout probability per recurrent layer")
            self.dropout = nn.ModuleList(nn.Dropout(probability) for probability in dropout)
        else:
            self.dropout = nn.Dropout(dropout)
        if readout not in self._readout_kinds:
            raise ValueError("Unknown stacked LSTM readout {!r}".format(readout))
        self.output_kind = self._readout_kinds[readout]
        self.feature_size = self.output_size = width
        self.aggregator = LastStep()
        self.dropout_last = dropout_last

    def forward(self, x):
        """Encode a sensor window and return its final recurrent state.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Last recurrent output (batch, output_size), or the full sequence
            (batch, time, output_size) in sequence mode.
        """
        encoded = self.encode_features(x)
        return encoded if self.output_kind == "sequence" else self.aggregator(encoded)

    def encode_features(self, x):
        """Return the complete sequence after the recurrent stack.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Complete output of shape (batch, encoded_time, output_size).
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        return self._encode_prepared(x)

    def forward_prepared(self, x):
        """Encode an already prepared sequence and return its final state.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Last recurrent output (batch, output_size), or the full sequence
            (batch, time, output_size) in sequence mode.
        """
        encoded = self._encode_prepared(x)
        return encoded if self.output_kind == "sequence" else self.aggregator(encoded)

    def _encode_prepared(self, x):
        if self.norm is not None and self.feature_extractor is not None:
            x = self.norm(x)
        x = run_lstm_stack(x, self.layers, self.dropout)
        if self.dropout_last:
            dropout_layer = self.dropout[-1] if isinstance(self.dropout, nn.ModuleList) else self.dropout
            x = dropout_layer(x)
        return x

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
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    normalize : bool
        Enable normalization for this component. Default is ``True``.
    dropout_last : bool
        Apply dropout after the last hidden layer as well. Default is
        ``False``.
    """

    output_kind = 'vector'
    feature_kind = 'sequence'

    def __init__(self, input_dim, hidden_sizes=(32, 64), dropout=0.2,
                 feature_extractor=None, normalize=True, dropout_last=False):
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
        self.dropout = nn.Dropout(dropout)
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
            Last recurrent state of shape (batch, output_size).
        """
        return self.aggregator(self.encode_features(x))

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
            Last recurrent state of shape (batch, output_size).
        """
        return self.aggregator(self._encode_prepared(x))

    def _encode_prepared(self, x):
        if self.norm is not None and self.feature_extractor is not None:
            x = self.norm(x)
        x = run_lstm_stack(x, self.layers, self.dropout)
        if self.dropout_last:
            x = self.dropout(x)
        return x

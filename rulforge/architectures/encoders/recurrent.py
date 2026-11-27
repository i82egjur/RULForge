"""Recurrent encoders for deterministic RUL and contrastive learning."""
import torch
from torch import nn


class StackedLSTM(nn.Module):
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
            self.layers.append(nn.LSTM(width, hidden, batch_first=True))
            width = hidden
        self.dropout = nn.Dropout(dropout)
        self.output_size = width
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
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        return self.forward_prepared(x)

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
        if self.norm is not None and self.feature_extractor is not None:
            x = self.norm(x)
        for index, layer in enumerate(self.layers):
            if index:
                x = self.dropout(x)
            x, _ = layer(x)
        if self.dropout_last:
            x = self.dropout(x)
        return x[:, -1, :]


class LSTMEncoder(nn.Module):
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
    readout : {'last', 'hidden', 'state'}
        Select the last output, last hidden state or complete Torch LSTM
        result. A bidirectional vector readout concatenates terminal states
        from both directions. Default is ``'last'``.
    projection_dim : int or None
        Width of the projection, if specified. Default is ``None``.
    """

    def __init__(self, input_dim, hidden_dim, num_layers, dropout=0.,
                 bidirectional=False, normalize=False, feature_extractor=None,
                 readout="last", projection_dim=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.num_layers = num_layers
        self.enc_dim = hidden_dim * (2 if bidirectional else 1)
        self.output_size = projection_dim if projection_dim is not None else self.enc_dim
        self.norm = nn.LayerNorm(input_dim) if normalize else None
        self.readout = readout
        lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.)
        self.lstm = lstm
        self.head = None
        if projection_dim is not None:
            self.head = nn.Sequential(nn.Linear(self.enc_dim, hidden_dim), nn.SELU(inplace=True),
                                      nn.Linear(hidden_dim, projection_dim))

    def _recur(self, x):
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
            if self.norm is not None:
                x = self.norm(x)
        return self.lstm(x)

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
        sequence, (hidden, _) = self._recur(x)
        if self.lstm.bidirectional:
            latent = torch.cat((hidden[-2], hidden[-1]), dim=1)
        elif self.readout == "hidden":
            latent = hidden[-1]
        else:
            latent = sequence[:, -1, :]
        return sequence, latent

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
        if self.readout == "state":
            return self._recur(x)
        _, latent = self.sequence(x)
        return self.head(latent) if self.head is not None else latent

def bidirectional_lstm(input_dim, hidden_dim=24, num_layers=2, dropout=0.1, feature_extractor=None):
    """Construct an LSTM encoder that concatenates the last states of both
    directions.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``24``.
    num_layers : int
        Number of stacked layers or blocks. Default is ``2``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    """
    return LSTMEncoder(input_dim, hidden_dim, num_layers, dropout,
                       bidirectional=True, normalize=True, feature_extractor=feature_extractor)


def last_state_lstm(input_dim, hidden_dim=32, num_layers=2, feature_extractor=None):
    """Construct an LSTM encoder that returns the last time step.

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
    """
    return LSTMEncoder(input_dim, hidden_dim, num_layers, feature_extractor=feature_extractor)


def koopman_lstm(input_dim, output_size=32, hidden_dim=128, num_layers=2, dropout=0.1):
    """Construct a recurrent encoder with a projected Koopman readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_size : int
        Width of the output representation. Default is ``32``.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    num_layers : int
        Number of stacked layers or blocks. Default is ``2``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """
    return LSTMEncoder(input_dim, hidden_dim, num_layers, dropout, readout="hidden",
                       projection_dim=output_size)


def seq2seq_lstm(input_size, num_layers, num_hiddem):
    """Construct a batch-first recurrent encoder that exposes both sequence and
    final states.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    num_layers : int
        Number of stacked layers or blocks.
    num_hiddem : int
        Historical parameter name for the hidden width of each LSTM layer.
    """
    return LSTMEncoder(input_size, num_hiddem, num_layers, readout="state")

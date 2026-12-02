"""Shared batch-first LSTM construction and sequence processing."""
from torch import nn


def native_lstm(input_dim, hidden_dim, num_layers=1, dropout=0., bidirectional=False):
    return nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                   bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.)


def run_lstm_stack(x, layers, dropout):
    """Run separate LSTMs in order, applying dropout between layers."""
    for index, layer in enumerate(layers):
        if index:
            dropout_layer = dropout[index - 1] if isinstance(dropout, nn.ModuleList) else dropout
            x = dropout_layer(x)
        x, _ = layer(x)
    return x

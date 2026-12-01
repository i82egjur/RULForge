import torch
from rulforge.components.generic.decoders.recurrent.additive_attention import AdditiveAttentionForSeq
from rulforge.components._registry import build_regressor
from rulforge.components.generic.decoders.base import BaseDecoder


class Seq2SeqDecoder(BaseDecoder):
    """Decode recurrent states and attention context to a RUL readout.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    num_layers : int
        Number of stacked layers or blocks.
    num_hidden : int
        Width of the hidden representation.
    seq_len : int
        Number of time steps expected per sequence.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """

    input_kind = 'lstm_state'
    output_kind = 'point_with_attention'
    def __init__(self, input_size, num_layers, num_hidden, seq_len, attention_size, regressor=None):
        """See the class documentation for initialization parameters."""
        super(Seq2SeqDecoder, self).__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size+num_hidden,
                                  num_layers=num_layers,
                                  hidden_size=num_hidden,
                                  batch_first=True)
        self.attention = AdditiveAttentionForSeq(num_hidden=num_hidden,
                                                 attention_size=attention_size,
                                                 seq_len=seq_len)
        self.Linear = build_regressor(regressor or "linear", input_dim=num_hidden,
                                      input_kind="vector", prediction_kind="point_column")

    def forward(self, decoder_x, encoder_output, encoder_state):
        """Decode an attended context and its recurrent state to point RUL.

        Parameters
        ----------
        decoder_x : torch.Tensor
            Decoder inputs of shape (batch, time, input_features).
        encoder_output : torch.Tensor
            Encoder outputs of shape (batch, time, hidden).
        encoder_state : tuple of torch.Tensor
            Encoder hidden and cell states, each (layers, batch, hidden).

        Returns
        -------
        tuple of torch.Tensor
            Point forecast (batch, 1) and attention weights (batch, seq_len).
        """
        output, attention_weights = self.attention(encoder_output, encoder_state[0])  # encoder_state[0]表示h
        output = torch.cat((output, decoder_x), dim=-1)
        output, _ = self.lstm(output, encoder_state)
        output = output.squeeze(1)
        output = self.Linear(output)
        return output, attention_weights

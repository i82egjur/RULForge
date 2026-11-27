"""Recurrent decoders for reconstruction and sequence-to-sequence regression."""
import torch
from torch import nn

from rulforge.architectures.components.attention import AdditiveAttentionForSeq
from rulforge.architectures.registry import build_regressor

class AttentionDecoder(nn.Module):
    """Decode a latent vector into a reconstructed sequence with recurrent
    attention.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    seq_len : int
        Number of time steps expected per sequence.
    output_dim : int
        Number of output features.
    num_layers_lstm : int
        Number of stacked layers or blocks. Default is ``3``.
    num_hidden_lstm : int
        Width of the hidden representation. Default is ``32``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    """
    def __init__(
        self,
        latent_dim,        
        seq_len,          
        output_dim,        
        num_layers_lstm=3, 
        num_hidden_lstm=32,
        dropout=0.2,
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()
        
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.latent_to_hidden = nn.Linear(latent_dim, num_hidden_lstm)
        self.lstm = nn.LSTM(
            input_size=num_hidden_lstm,
            hidden_size=num_hidden_lstm,
            num_layers=num_layers_lstm,
            batch_first=True,
            dropout=dropout if num_layers_lstm > 1 else 0.0,
        )
        
        self.reconstruction_head = nn.Linear(num_hidden_lstm, output_dim)
        
    def forward(self, z):        
        """Repeat projected latents over time and reconstruct each time step.

        Parameters
        ----------
        z : torch.Tensor
            Floating-point latent values.

        Returns
        -------
        torch.Tensor
            Reconstruction of shape (batch, seq_len, output_dim).
        """
        h_projected = self.latent_to_hidden(z) # [batch_size, num_hidden_lstm]
        x_seq = h_projected.unsqueeze(1).repeat(1, self.seq_len, 1) # [batch_size, seq_len, num_hidden_lstm]
        lstm_output, _ = self.lstm(x_seq) # [batch_size, seq_len, num_hidden_lstm]
        x_recon = self.reconstruction_head(lstm_output) # [batch_size, seq_len, output_dim]
        
        return x_recon



class KoopmanDecoder(nn.Module):
    """Decode Koopman observables into a sensor sequence.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    seq_len : int
        Number of time steps expected per sequence.
    output_dim : int
        Number of output features.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    num_layers : int
        Number of stacked layers or blocks. Default is ``2``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """
    def __init__(self, latent_dim, seq_len, output_dim, hidden_dim=128, num_layers=2, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(latent_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SELU(inplace=True),
                                  nn.Linear(hidden_dim, output_dim))

    def forward(self, latent):
        """Recurrently decode a repeated Koopman observable to sensor features.

        Parameters
        ----------
        latent : torch.Tensor
            Floating latent vector of shape (batch, latent_features).

        Returns
        -------
        torch.Tensor
            Reconstruction of shape (batch, seq_len, output_dim).
        """
        output, _ = self.lstm(latent.unsqueeze(1).repeat(1, self.seq_len, 1))
        return self.head(output)


class Seq2SeqDecoder(nn.Module):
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

"""Recurrent decoders for reconstruction and sequence-to-sequence regression."""

from torch import nn
from rulforge.components.generic.decoders.base import BaseDecoder


class AttentionDecoder(BaseDecoder):
    """Decode a latent vector into a reconstructed sequence with an LSTM.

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

    input_kind = 'vector'
    output_kind = 'sensor_window'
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
        self.output_dim = output_dim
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

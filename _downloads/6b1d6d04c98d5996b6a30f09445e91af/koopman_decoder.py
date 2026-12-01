from torch import nn
from rulforge.components.generic.decoders.base import BaseDecoder


class KoopmanDecoder(BaseDecoder):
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

    input_kind = 'vector'
    output_kind = 'sensor_window'
    def __init__(self, latent_dim, seq_len, output_dim, hidden_dim=128, num_layers=2, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.output_dim = output_dim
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

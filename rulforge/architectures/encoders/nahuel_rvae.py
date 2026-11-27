"""Keras-compatible masked bidirectional variational encoder."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class MaskedVariationalLSTM(nn.Module):
    """Encode the last valid recurrent state as Gaussian latent moments.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``300``.
    latent_dim : int
        Number of latent coordinates. Default is ``2``.
    """
    def __init__(self, input_dim, hidden_dim=300, latent_dim=2):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_size = latent_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.mean = nn.Linear(2 * hidden_dim, latent_dim)
        self.logvar = nn.Linear(2 * hidden_dim, latent_dim)

    def initialize_weights(self):
        """Initialize the network weights."""
        hidden_dim = self.hidden_dim
        for suffix in ("", "_reverse"):
            kernel = getattr(self.lstm, "weight_ih_l0" + suffix)
            recurrent_kernel = getattr(self.lstm, "weight_hh_l0" + suffix)
            bias = getattr(self.lstm, "bias_ih_l0" + suffix)
            extra_bias = getattr(self.lstm, "bias_hh_l0" + suffix)
            # Keras stores one bias, with the forget gate initialized to 1.
            nn.init.xavier_uniform_(kernel)
            nn.init.orthogonal_(recurrent_kernel)
            nn.init.zeros_(bias)
            nn.init.zeros_(extra_bias)
            with torch.no_grad():
                bias[hidden_dim:2 * hidden_dim].fill_(1.)
            extra_bias.requires_grad_(False)
        for layer in (self.mean, self.logvar):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _encode_sequence(self, sequence):
        valid = (sequence != -99.).any(dim=2)
        if valid.all().item():
            _, (hidden, _) = self.lstm(sequence)
            return torch.cat((hidden[0], hidden[1]), dim=1)

        # Keras skips masked timesteps anywhere in the window, including its interior.
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0)
        _, order = (positions + (valid == 0).long() * sequence.size(1)).sort(dim=1)
        compact = sequence.gather(1, order.unsqueeze(2).expand_as(sequence))
        lengths, sort_indices = valid.long().sum(dim=1).sort(descending=True)
        nonempty = (lengths > 0).to(sequence.dtype).unsqueeze(1)
        # Packed sequences require positive lengths. Clear dummy input and state
        # for fully masked rows so their output and recurrent gradients are zero.
        compact = compact.index_select(0, sort_indices) * nonempty.unsqueeze(1)
        packed = pack_padded_sequence(compact, lengths.clamp(min=1).cpu().tolist(), batch_first=True)
        _, (hidden, _) = self.lstm(packed)
        _, restore_order = sort_indices.sort()
        encoded = torch.cat((hidden[0], hidden[1]), dim=1) * nonempty
        return encoded.index_select(0, restore_order)

    def forward(self, sequence):
        """Map the last valid recurrent state to a Gaussian mean and log variance.

        Parameters
        ----------
        sequence : torch.Tensor
            Floating windows of shape (batch, time, input_dim). Entirely zero time
            rows are treated as padding.

        Returns
        -------
        tuple of torch.Tensor
            Gaussian mean and log variance, each (batch, latent_dim).
        """
        encoded = self._encode_sequence(sequence)
        return self.mean(encoded), self.logvar(encoded)

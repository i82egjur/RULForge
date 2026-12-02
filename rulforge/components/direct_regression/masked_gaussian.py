"""Keras-compatible masked bidirectional variational encoder."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from rulforge.components.generic.projectors.last_state import LastState
from rulforge.components.generic.projectors.masked_lstm_output import MaskedLSTMOutput
from rulforge.components.generic.projectors.gaussian import GaussianProjection
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.native_lstm import native_lstm


class MaskedVariationalLSTM(BaseEncoder):
    """Encode the last valid recurrent state as Gaussian latent moments.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``300``.
    latent_dim : int
        Number of latent coordinates. Default is ``2``.
    mask_value : float, optional
        A time step is ignored when every channel equals this value.
        The default ``-99.0`` preserves the historical RVE input convention.
    """

    output_kind = 'logvar_vector'
    feature_kind = 'masked_lstm_state'
    bidirectional = True
    mask_value = -99.0

    def __init__(self, input_dim, hidden_dim=300, latent_dim=2, *, mask_value=-99.0):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_value = mask_value
        self.output_size = latent_dim
        self.feature_size = 2 * hidden_dim
        self.lstm = native_lstm(input_dim, hidden_dim, bidirectional=True)
        self.aggregator = LastState(bidirectional=True)
        self.projector = GaussianProjection(self.feature_size, latent_dim)

    @property
    def mean(self):
        """Return the latent location affine."""
        return self.projector.location

    @property
    def logvar(self):
        """Return the latent log-variance affine."""
        return self.projector.dispersion


    def initialize_weights(self):
        """Initialize the network weights.

        Returns
        -------
        None
            Recurrent and projection parameters are initialized in place.
        """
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

    def encode_features(self, sequence):
        """Return recurrent outputs, states and the original validity metadata.

        Parameters
        ----------
        sequence : torch.Tensor
            Input of shape (batch, time, channels), using ``mask_value`` in every channel at masked times.

        Returns
        -------
        tuple
            Recurrent sequence, states, validity mask, lengths and optional sort order.
        """
        valid = (sequence != self.mask_value).any(dim=2)
        lengths = valid.long().sum(dim=1)
        if valid.all().item():
            output, states = self.lstm(sequence)
            return MaskedLSTMOutput(output, states, valid, lengths, None)

        # Keras skips masked timesteps anywhere in the window, including its interior.
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0)
        _, order = (positions + (valid == 0).long() * sequence.size(1)).sort(dim=1)
        compact = sequence.gather(1, order.unsqueeze(2).expand_as(sequence))
        sorted_lengths, sort_indices = lengths.sort(descending=True)
        nonempty = (sorted_lengths > 0).to(sequence.dtype).unsqueeze(1)
        # Packed sequences require positive lengths. Clear dummy input and state
        # for fully masked rows so their output and recurrent gradients are zero.
        compact = compact.index_select(0, sort_indices) * nonempty.unsqueeze(1)
        packed = pack_padded_sequence(compact, sorted_lengths.clamp(min=1).cpu().tolist(), batch_first=True)
        output, states = self.lstm(packed)
        _, restore_order = sort_indices.sort()
        states = tuple((state * nonempty).index_select(1, restore_order) for state in states)
        return MaskedLSTMOutput(output, states, valid, lengths, sort_indices)

    def _encode_sequence(self, sequence):
        return self.aggregator(self.encode_features(sequence))

    def forward(self, sequence):
        """Map the last valid recurrent state to a Gaussian mean and log variance.

        Parameters
        ----------
        sequence : torch.Tensor
            Floating windows of shape (batch, time, input_dim). Time steps whose
            channels all equal ``mask_value`` are treated as padding.

        Returns
        -------
        tuple of torch.Tensor
            Gaussian mean and log variance, each (batch, latent_dim).
        """
        encoded = self._encode_sequence(sequence)
        return self.projector(encoded)

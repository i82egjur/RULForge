"""Conditional generation in the discriminator input feature space."""
import torch
from torch import nn
from rulforge.components.generic.decoders.base import BaseDecoder


class ConditionalGenerator(BaseDecoder):
    """Generate a synthetic sensor feature window from Gaussian noise and a RUL
    condition.

    Parameters
    ----------
    n_features : int
        Number of features generated per time step.
    seq_len : int
        Number of time steps expected per sequence.
    noise_dim : int
        Number of independent generator noise coordinates. Default is ``200``.
    hidden_sizes : sequence of int or None
        Widths of successive hidden layers. Default is ``(200, 100)``.
    channels_first : bool
        Use (batch, channels, time) for the component's external signal layout
        when true. Default is ``True``.
    """

    input_kind = 'conditional_noise'
    output_kind = 'conditioned_window'
    def __init__(self, n_features, seq_len, noise_dim=200,
                 hidden_sizes=(200, 100), channels_first=True):
        """See the class documentation for initialization parameters."""
        super(ConditionalGenerator, self).__init__()
        self.n_features = int(n_features)
        self.seq_len = int(seq_len)
        self.noise_dim = int(noise_dim)
        self.channels_first = channels_first
        modules = []
        prev = self.noise_dim + 1
        for width in hidden_sizes:
            modules += [nn.Linear(prev, int(width)), nn.Tanh()]
            prev = int(width)
        modules.append(nn.Linear(prev, self.n_features * self.seq_len))
        self.net = nn.Sequential(*modules)

    def forward(self, z, p):
        """Generate one feature window per noise draw and conditioning RUL.

        Parameters
        ----------
        z : torch.Tensor
            Floating noise of shape (batch, noise_dim).
        p : torch.Tensor
            Conditioning RUL with one real value per draw, as a vector or column.

        Returns
        -------
        torch.Tensor
            Generated features (batch, features, time) when channels_first is true,
            otherwise (batch, time, features).
        """
        p = p.view(-1, 1)
        if z.size(0) != p.size(0):
            raise ValueError('Noise and conditional label need identical batch size')
        flat = self.net(torch.cat([z, p], dim=1))
        if self.channels_first:
            return flat.view(z.size(0), self.n_features, self.seq_len)
        return flat.view(z.size(0), self.seq_len, self.n_features)

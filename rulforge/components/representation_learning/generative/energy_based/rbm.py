"""Convolutional restricted Boltzmann machines for filter pretraining."""
from rulforge.components.representation_learning.generative.losses.energy import rbm_phase_statistics

import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.generic.encoders.base import BaseEncoder

class ConvolutionalRBM(BaseEncoder):
    """Convolutional restricted Boltzmann machine with one-step contrastive
    divergence.

    Parameters
    ----------
    channels : int
        Number of signal channels after any feature extraction.
    filters : int
        Width of the convolutional channel dimension.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    """

    output_kind = 'feature_map'
    def __init__(self, channels, filters, feature_extractor=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.output_size = filters
        self.feature_extractor = feature_extractor
        self.norm = nn.LayerNorm(channels) if feature_extractor is not None else None
        if self.norm is not None:
            for parameter in self.norm.parameters():
                parameter.requires_grad_(False)
        self.interaction = nn.Conv1d(channels, filters, 3, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(1, filters, 1))
        self.visible_bias = nn.Parameter(torch.zeros(1, channels, 1))
        # The upstream constructor receives log(sigma)=1 and freezes it.
        self.register_buffer("log_sigma", torch.ones(1, channels, 1))

    def hidden_sample(self, visible):
        """Calculate the deterministic hidden activation conditional on the visible
        sequence.

        Parameters
        ----------
        visible : torch.Tensor
            Floating visible or hidden activation of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Hidden activations of shape (batch, filters, time - 2).
        """
        interaction = self.interaction(visible) + self.hidden_bias
        return F.relu(interaction + torch.sigmoid(interaction))

    def visible_sample(self, hidden, noise):
        """Reconstruct visible windows from hidden states and supplied noise.

        Parameters
        ----------
        hidden : torch.Tensor
            Floating visible or hidden activation of shape (batch, channels, time).
        noise : torch.Tensor
            Noise tensor added to the reconstructed visible activation.

        Returns
        -------
        torch.Tensor
            Reconstructed noisy visible activations of shape (batch, channels, time).
        """
        mean = (F.conv_transpose1d(hidden, self.interaction.weight) + self.visible_bias)
        return mean * torch.exp(2 * self.log_sigma) + noise * self.log_sigma.exp()

    def phase_statistics(self, visible, hidden):
        """Calculate the energy statistic for one phase of contrastive divergence.

        Parameters
        ----------
        visible : torch.Tensor
            Floating visible or hidden activation of shape (batch, channels, time).
        hidden : torch.Tensor
            Floating visible or hidden activation of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Energy statistic used by the contrastive-divergence objective.
        """
        return rbm_phase_statistics(self.interaction(visible), visible, hidden,
                                    self.visible_bias, self.hidden_bias)

    def prepare_visible(self, inputs):
        """Prepare visible.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating-point input to this layer.

        Returns
        -------
        torch.Tensor
            Prepared visible windows of shape (batch, channels, time).
        """
        if self.feature_extractor is not None:
            inputs = self.norm(self.feature_extractor(inputs))
        return inputs.transpose(1, 2).contiguous()

    def forward(self, inputs):
        """Compute convolutional hidden activations from a sensor window.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating time-major windows of shape (batch, time, channels),
            optionally transformed by the attached extractor.

        Returns
        -------
        torch.Tensor
            Hidden activations of shape (batch, filters, time - 2).
        """
        return self.hidden_sample(self.prepare_visible(inputs))

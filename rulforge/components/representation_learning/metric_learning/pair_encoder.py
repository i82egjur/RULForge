"""Adapt window layouts for a shared paired encoder."""
from torch import nn
from rulforge.components.generic.encoder_readout import _window_input


class PairEncoder(nn.Module):
    """Encode paired trajectories with a shared encoder.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels).
    channels : int
        Number of signal channels after any feature extraction.
    """
    def __init__(self, encoder, feature_extractor, channels):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = encoder
        self.feature_extractor = feature_extractor
        self.norm = nn.LayerNorm(channels) if feature_extractor is not None else None

    def forward(self, x):
        """Encode the windows with optional feature extraction and normalization.

        Parameters
        ----------
        x : torch.Tensor
            Floating time-major windows (batch, time, channels) passed to a
            channel-first encoder.

        Returns
        -------
        torch.Tensor
            Per-window latent vector of shape (batch, latent_features).
        """
        if self.feature_extractor is not None:
            x = self.norm(self.feature_extractor(x))
        return self.encoder(_window_input(self.encoder, x))

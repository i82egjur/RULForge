"""Convolution and global average pooling for paired RUL regression."""
from torch import nn


class PooledConv(nn.Module):
    """Encode each window by temporal convolution and average pooling.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    embed_dim : int
        Width of the embedding. Default is ``128``.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``10``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    """
    def __init__(self, input_dim, embed_dim=128, kernel_size=10, feature_extractor=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.output_size = embed_dim
        self.ln = nn.LayerNorm(input_dim)
        self.conv = nn.Conv1d(input_dim, embed_dim, kernel_size, padding=kernel_size // 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.act = nn.Tanh()

    def forward(self, x):
        """Convolve sensor windows and pool across time.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Pooled embedding of shape (batch, embed_dim).
        """
        if self.feature_extractor is not None:
            x = self.ln(self.feature_extractor(x))
        return self.pool(self.act(self.conv(x.transpose(1, 2).contiguous()))).squeeze(-1)

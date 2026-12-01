from torch import nn


class TemporalChannels(nn.Module):
    """Transpose time and channel axes of a three-dimensional tensor."""

    def forward(self, x):
        return x.transpose(1, 2)

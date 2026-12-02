from torch import nn


class _ExpandFilter(nn.Module):
    """Add the singleton filter axis to (batch, time, sensors)."""

    def forward(self, x):
        return x.unsqueeze(1)

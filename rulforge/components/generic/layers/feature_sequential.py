from itertools import islice
from torch import nn


class FeatureSequential(nn.Sequential):
    """An ordered preset stack with a boundary before its output readout."""

    def __init__(self, *layers, feature_end=None, feature_kind=None, feature_size=None):
        super().__init__(*layers)
        self.feature_end = len(self) if feature_end is None else feature_end
        self.feature_kind = feature_kind
        self.feature_size = feature_size

    def encode_features(self, x):
        """Run the feature stages while keeping the original module keys."""
        for layer in islice(self, self.feature_end):
            x = layer(x)
        return x

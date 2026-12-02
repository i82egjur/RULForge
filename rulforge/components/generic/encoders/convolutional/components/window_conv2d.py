"""Shared convolution and readout assembly for fixed-window image encoders."""
from torch import nn

from rulforge.components.generic.layers.feature_sequential import FeatureSequential
from rulforge.components.generic.encoders.convolutional.components.window_encoder import _WindowEncoder
from rulforge.components.generic.projectors.flatten import Flatten


class _Conv2dWindowEncoder(_WindowEncoder):
    _convolution_layout = "image"

    def _configure_convolutions(self, stages, flattened_size, *, dropout, bias,
                                projection_size=None):
        layers = []
        channels = 1
        for filters, kernel, padding, pool in stages:
            convolution = nn.Conv2d(channels, filters, kernel, padding=padding, bias=bias)
            layers.extend(self._hidden(convolution, self.activation, dropout))
            if pool is not None:
                layers.append(pool)
            channels = filters

        readout = [Flatten()]
        self.output_size = flattened_size
        if projection_size is not None:
            readout.extend(self._hidden(nn.Linear(flattened_size, projection_size),
                                        self.activation, dropout))
            self.output_size = projection_size

        self.layers = FeatureSequential(*layers, *readout, feature_end=len(layers),
                                        feature_kind="feature_map", feature_size=channels)

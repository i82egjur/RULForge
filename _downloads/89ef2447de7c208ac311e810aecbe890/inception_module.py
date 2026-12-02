"""Temporal CNN encoders using Keras layer semantics.

Adapted from the CeRULEo catalog at revision
1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc (MIT).
See third_party/licenses/CeRULEo-MIT.txt for the upstream notice.
"""

from torch import nn
from rulforge.components.generic.layers.batch_norm import CatalogBatchNorm
from rulforge.components.generic.layers.same_conv_1d import SameConv1d
from rulforge.components.generic.projectors.temporal_average import TemporalAverage
from rulforge.components.generic.layers.temporal_channels import TemporalChannels
from rulforge.components.generic.layers.window_shape import WindowChannels
from rulforge.components.generic.layers.feature_sequential import FeatureSequential
from rulforge.components.generic.encoders.convolutional.components.inception_branches import concatenate_branches
from rulforge.components.generic.encoders.convolutional.inception_time.inception_residual import _InceptionResidual


class _InceptionModule(nn.Module):
    def __init__(self, channels, filters, kernels, bottleneck):
        super().__init__()
        self.bottleneck = (SameConv1d(channels, bottleneck, 1, bias=False)
                           if bottleneck is not None and channels > 1 else nn.Sequential())
        width = bottleneck if bottleneck is not None and channels > 1 else channels
        self.branches = nn.ModuleList(SameConv1d(width, filters, kernel, bias=False)
                                      for kernel in kernels)
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1),
                                  SameConv1d(channels, filters, 1, bias=False))
        self.normalize = CatalogBatchNorm((len(kernels) + 1) * filters)

    def forward(self, x):
        reduced = self.bottleneck(x)
        features = concatenate_branches(reduced, self.branches, pool=self.pool, pool_input=x)
        return self.normalize(features).relu()

    @staticmethod
    def inception_time(input_dim, nb_filters, use_residual, use_bottleneck,
                       depth, kernel_size, bottleneck_size, inception_number):
        """Encode a time-major window with temporal inception and global averaging.

        Parameters
        ----------
        input_dim : int
            Input channel count in (batch, time, channels).
            The temporal dimension may vary.
        nb_filters : int
            Width of each temporal and pooled branch.
        use_residual, use_bottleneck : bool
            Enable periodic projected shortcuts and pointwise channel reduction.
        depth : int
            Number of inception modules.
        kernel_size, inception_number : int
            Longest temporal kernel and number of progressively halved kernels.
        bottleneck_size : int
            Width of the pointwise channel reduction.

        Returns
        -------
        torch.nn.Module
            Encoder returning (B, D) embeddings after global temporal averaging.

        References
        ----------
        Ismail Fawaz et al. (2020). https://doi.org/10.1007/s10618-020-00710-y
        """
        shape = WindowChannels(input_dim)
        channels = input_dim
        if any(type(v) is not int or v < 1 for v in
               (nb_filters, bottleneck_size, kernel_size, inception_number)):
            raise ValueError("InceptionTime widths and kernel counts must be positive integers")
        if type(depth) is not int or depth < 0:
            raise ValueError("InceptionTime depth must be a nonnegative integer")
        if inception_number > kernel_size.bit_length():
            raise ValueError("InceptionTime kernels must remain positive at every scale")
        kernels = [kernel_size // (2 ** i) for i in range(inception_number)]
        output = (inception_number + 1) * nb_filters
        operations = [shape, TemporalChannels()]
        group, residual_width = [], channels
        for index in range(depth):
            group.append(_InceptionModule(channels, nb_filters, kernels,
                                         bottleneck_size if use_bottleneck else None))
            channels = output
            if use_residual and index % 3 == 2:
                operations.append(_InceptionResidual(group, residual_width, output))
                group, residual_width = [], output
        operations.extend(group)
        encoder = FeatureSequential(*operations, TemporalAverage(), feature_end=len(operations),
                                    feature_kind="channel_first_sequence", feature_size=channels)
        encoder.output_size = channels
        encoder.output_kind = "vector"
        return encoder


inception_time = _InceptionModule.inception_time

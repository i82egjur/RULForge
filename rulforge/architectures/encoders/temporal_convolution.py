"""Temporal CNN encoders using Keras layer semantics.

Adapted from the CeRULEo catalog at revision
1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc (MIT).
See third_party/licenses/CeRULEo-MIT.txt for the upstream notice.
"""
import torch
from torch import nn

from rulforge.architectures.components.convolution import Flatten
from rulforge.architectures.components.keras_compat import (
    CatalogBatchNorm, RegularizedLinear, SameConv1d, SameConv2d, TemporalAverage,
    TemporalChannels, WindowShape, glorot, normalized_relu,
)
from rulforge.architectures.regressors.dense import activation_layer, dense_hidden_layers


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
        return self.normalize(torch.cat([branch(reduced) for branch in self.branches]
                                        + [self.pool(x)], dim=1)).relu()


class _InceptionResidual(nn.Module):
    def __init__(self, modules, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(*modules)
        self.shortcut = nn.Sequential(SameConv1d(in_channels, out_channels, 1, bias=False),
                                      CatalogBatchNorm(out_channels))

    def forward(self, x):
        return (self.main(x) + self.shortcut(x)).relu()


def inception_time(input_shape, nb_filters, use_residual, use_bottleneck,
                   depth, kernel_size, bottleneck_size, inception_number):
    """Encode a time-major window with temporal inception and global averaging.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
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
    """
    shape = WindowShape(input_shape)
    channels = shape.input_shape[1]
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
    operations.extend((*group, TemporalAverage()))
    encoder = nn.Sequential(*operations)
    encoder.output_size = channels
    return encoder


class _MultiviewConvolutions(nn.Module):
    """Project a window and concatenate convolutional views along time."""

    def __init__(self, input_shape, view_kernels):
        super().__init__()
        length, channels = input_shape
        self.shape = input_shape
        self.stem = SameConv2d(1, length, (1, 1))
        self.branches = nn.ModuleList(
            nn.Sequential(SameConv2d(length, length, (size, size)), nn.ReLU(),
                          SameConv2d(length, length, (size, size)), nn.ReLU())
            for size in view_kernels)
        self.collapse = glorot(nn.Conv2d(length, length, (length, channels)))

    def forward(self, x):
        # Retain the upstream transpose and reshape storage order. A singleton
        # filter axis repairs its non-element-preserving target shape.
        x = x.transpose(1, 2).contiguous().view(x.size(0), 1, *self.shape)
        base = self.stem(x).relu()
        combined = torch.cat([base] + [branch(base) for branch in self.branches], dim=2)
        return self.collapse(combined).permute(0, 2, 3, 1)


def multiview_width(input_shape, view_kernels):
    """Return the flattened width after full-window convolutional collapse."""
    length, _ = WindowShape(input_shape).input_shape
    return length * (len(view_kernels) * length + 1)


def multiview_cnn(input_shape, view_kernels, projection=()):
    """Encode a window with parallel 2D views and an optional dense projection.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    view_kernels : sequence of int
        Square kernel sizes, each applied twice in its own branch.
    projection : sequence of torch.nn.Module, optional
        Initialized dense feature layers to append after flattening.
    """
    shape = WindowShape(input_shape)
    if any(type(size) is not int or size < 1 for size in view_kernels):
        raise ValueError("View kernel sizes must be positive integers")
    encoder = nn.Sequential(shape, _MultiviewConvolutions(shape.input_shape, view_kernels),
                            Flatten(), *projection)
    encoder.output_size = next((layer.out_features for layer in reversed(projection)
                                if isinstance(layer, nn.Linear)),
                               multiview_width(shape.input_shape, view_kernels))
    return encoder


class _ExpandFilter(nn.Module):
    """Add the singleton filter axis to (batch, time, sensors)."""

    def forward(self, x):
        return x.unsqueeze(1)


class _ScaleBlock(nn.Module):
    def __init__(self, in_channels, n_hidden, scales, activation):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(SameConv2d(in_channels, n_hidden, (scale, 1)), activation_layer(activation))
            for scale in scales)

    def forward(self, x):
        return torch.stack([branch(x) for branch in self.branches], dim=0).sum(dim=0)


def _temporal_convolutions(in_filters, layers, activation, output_kernel):
    for filters, kernel in (*layers, (1, output_kernel)):
        if any(type(value) is not int or value < 1 for value in (filters, kernel)):
            raise ValueError("Convolution filters and kernels must be positive integers")
        yield SameConv2d(in_filters, filters, (kernel, 1))
        yield activation_layer(activation)
        in_filters = filters


def multiscale_conv(input_shape, n_msblocks, scales, n_hidden, l2, dropout,
                    activation, convolutional_layers, output_kernel, dense_dimension, dense_activation):
    """Encode with summed multiscale maps followed by a normalized projection.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    n_msblocks : int
        Number of blocks using parallel temporal kernels.
    scales : sequence of int
        Kernel lengths in each parallel block.
    n_hidden : int
        Width of each parallel branch.
    l2, dropout : float
        Kernel penalty coefficient and dropout for the dense projection.
    activation : str
        Activation for the temporal convolutions.
    convolutional_layers : sequence of tuple of int
        Filter counts and temporal kernel lengths after the multiscale blocks.
    output_kernel : int
        Length of the temporal kernel that reduces the stack to one map.
    dense_dimension : int
        Width of the normalized feature vector.
    dense_activation : str
        Activation after projection and normalization.
    """
    shape = WindowShape(input_shape)
    length, channels = shape.input_shape
    if type(n_msblocks) is not int or n_msblocks < 0:
        raise ValueError("n_msblocks must be a nonnegative integer")
    if type(n_hidden) is not int or n_hidden < 1:
        raise ValueError("n_hidden must be a positive integer")
    if not scales or any(type(v) is not int or v < 1 for v in scales):
        raise ValueError("scales must contain positive temporal kernel lengths")
    operations = [shape, _ExpandFilter()]
    filters = 1
    for _ in range(n_msblocks):
        operations.append(_ScaleBlock(filters, n_hidden, scales, activation))
        filters = n_hidden
    operations.extend(_temporal_convolutions(filters, convolutional_layers, activation, output_kernel))
    operations.extend((Flatten(), RegularizedLinear(length * channels, dense_dimension, l2),
                       CatalogBatchNorm(dense_dimension), activation_layer(dense_activation),
                       nn.Dropout(dropout)))
    encoder = nn.Sequential(*operations)
    encoder.output_size = dense_dimension
    return encoder


def temporal_conv(input_shape, convolutional_layers, dropout, dense_dimension,
                  convolutional_activation, output_kernel):
    """Encode a window using per-sensor temporal filters and a dense projection.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    convolutional_layers : sequence of tuple of int
        Filter counts and temporal SAME kernel lengths.
    dropout : float
        Dropout applied to the flattened convolutional map.
    dense_dimension : int
        Width of the final feature vector.
    convolutional_activation : str
        Activation for the convolutions and the final dense projection.
    output_kernel : int
        Length of the temporal kernel that reduces the stack to one map.
    """
    shape = WindowShape(input_shape)
    length, channels = shape.input_shape
    operations = [shape, _ExpandFilter()]
    operations.extend(_temporal_convolutions(1, convolutional_layers, convolutional_activation, output_kernel))
    operations.extend((Flatten(), nn.Dropout(dropout)))
    operations.extend(dense_hidden_layers(length * channels, (dense_dimension,),
                                          convolutional_activation, initializer=glorot).values())
    encoder = nn.Sequential(*operations)
    encoder.output_size = dense_dimension
    return encoder


class XCMEncoder(nn.Module):
    """Compute parallel per-sensor and joint temporal feature maps.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape. The spatial filter spans time.
    n_filters : int
        Width of both branches, the fusion convolution and dense projection.
    filter_window : int
        Kernel length in the joint temporal and fusion convolutions.
    dense_activation : str
        Activation for the fused feature vector.
    """

    def __init__(self, input_shape, n_filters, filter_window, dense_activation):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (n_filters, filter_window)):
            raise ValueError("XCM requires positive n_filters and filter_window")
        self.check_shape = WindowShape(input_shape)
        length, channels = self.check_shape.input_shape
        self.output_size = n_filters
        self.spatial = nn.Sequential(*normalized_relu(SameConv2d(1, n_filters, (length, 1))))
        self.temporal = nn.Sequential(*normalized_relu(SameConv1d(channels, n_filters, filter_window)))
        self.compress_spatial = nn.Sequential(SameConv2d(n_filters, 1, (1, 1)), nn.ReLU())
        self.compress_temporal = nn.Sequential(SameConv1d(n_filters, 1, 1), nn.ReLU())
        fusion = normalized_relu(SameConv1d(channels + 1, n_filters, filter_window))
        projection = dense_hidden_layers(n_filters, (n_filters,), dense_activation, initializer=glorot)
        self.fuse = nn.Sequential(*fusion, TemporalAverage(), *projection.values())

    def branch_features(self, x):
        """Return the spatial and temporal maps before compression."""
        x = self.check_shape(x)
        return self.spatial(x.unsqueeze(1)), self.temporal(x.transpose(1, 2))

    def combine_features(self, spatial, temporal):
        """Compress the two maps and return the fused feature vector."""
        spatial = self.compress_spatial(spatial).squeeze(1).transpose(1, 2)
        return self.fuse(torch.cat((spatial, self.compress_temporal(temporal)), dim=1))

    def forward(self, x):
        """Encode each effective window as one fused feature vector."""
        return self.combine_features(*self.branch_features(x))

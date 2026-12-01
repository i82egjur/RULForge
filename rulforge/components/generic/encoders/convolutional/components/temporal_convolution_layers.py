"""Construct per-sensor temporal layers for the convolutional encoders."""
from rulforge.components.generic.layers.dense_layers import activation_layer
from rulforge.components.generic.layers.same_conv_2d import SameConv2d


def temporal_convolution_layers(in_filters, layers, activation, output_kernel):
    for filters, kernel in (*layers, (1, output_kernel)):
        if any(type(value) is not int or value < 1 for value in (filters, kernel)):
            raise ValueError("Convolution filters and kernels must be positive integers")
        yield SameConv2d(in_filters, filters, (kernel, 1))
        yield activation_layer(activation)
        in_filters = filters

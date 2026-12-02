import torch
from torch import nn
from rulforge.components.generic.projectors.flatten import Flatten
from rulforge.components.generic.layers.same_conv_2d import SameConv2d
from rulforge.components.generic.layers.window_shape import WindowShape
from rulforge.components.generic.layers.initialization import glorot
from rulforge.components.generic.layers.feature_sequential import FeatureSequential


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

    @staticmethod
    def multiview_width(input_shape, view_kernels):
        """Return the flattened width after full-window convolutional collapse."""
        length, _ = WindowShape(input_shape).input_shape
        return length * (len(view_kernels) * length + 1)

    @staticmethod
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

        Returns
        -------
        torch.nn.Module
            Multiview feature network returning a vector for each observation.
        """
        shape = WindowShape(input_shape)
        if any(type(size) is not int or size < 1 for size in view_kernels):
            raise ValueError("View kernel sizes must be positive integers")
        width = _MultiviewConvolutions.multiview_width(shape.input_shape, view_kernels)
        encoder = FeatureSequential(shape, _MultiviewConvolutions(shape.input_shape, view_kernels),
                                    Flatten(), *projection, feature_end=2, feature_kind="feature_map",
                                    feature_size=shape.input_shape[0])
        encoder.output_size = next((layer.out_features for layer in reversed(projection)
                                    if isinstance(layer, nn.Linear)),
                                   width)
        encoder.output_kind = "vector"
        return encoder


multiview_width = _MultiviewConvolutions.multiview_width
multiview_cnn = _MultiviewConvolutions.multiview_cnn

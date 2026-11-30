"""Construct the scalar affine operation used for point and masked readouts."""

from torch import nn
from ...components.dense_layers import activation_layer
from ...components.initialization import glorot


class LinearReadout:
    @staticmethod
    def linear(input_dim, activation=None, glorot_init=False):
        """Construct a scalar affine readout with optional output activation.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        activation : str or None, optional
            Activation applied to the scalar output column.
        glorot_init : bool, optional
            Use Glorot uniform weights and a zero bias.
        """
        layer = nn.Linear(input_dim, 1)
        if glorot_init:
            glorot(layer)
        return nn.Sequential(layer, activation_layer(activation)) if activation is not None else layer


linear = LinearReadout.linear

from .sigmoid_column import SigmoidColumnHead

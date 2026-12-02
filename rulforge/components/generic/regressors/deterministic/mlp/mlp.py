"""Configurable dense readouts and the layouts used by published presets."""
from collections import OrderedDict

from torch import nn

from rulforge.components.generic.layers.initialization import glorot
from rulforge.components.generic.regressors.base import BaseRegressor
from rulforge.components.generic.regressors.deterministic.mlp.squeeze_output import SqueezeOutput
from rulforge.components.generic.layers.dense_layers import activation_layer, dense_layers


class MLPHead(nn.Sequential, BaseRegressor):
    """Point prediction from a vector, with an empty hidden layout for linear
    regression.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers. Default is ``()``.
    activation : str
        Activation name used after hidden affine layers. Default is ``'relu'``.
    dropout : float or None
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``None``.
    out_dim : int
        Number of output features. Default is ``1``.
    squeeze : bool
        Remove a singleton last output axis. Default is ``False``.
    glorot_init : bool, optional
        Use Glorot uniform weights and zero biases for all affine layers.
    named : bool
        Use named submodules in the checkpoint state dictionary.
    inplace : bool
        Request in-place variants of activations that support them.
    names : sequence of str or None
        Names of affine layers when building a named stack.
    dropout_last : bool
        Apply hidden dropout after the last hidden layer as well.
    after_dropout : str or None
        Optional activation applied after hidden dropout.
    input_dropout : float or None
        Drop probability for the input feature vector.
    input_batch_norm : bool
        Normalize input features across each training batch.
    output_activation : str or None
        Activation applied after the output affine layer and optional squeeze.
    container_name : str or None
        Optional submodule prefix for checkpoint keys.
    """

    input_kind = 'vector'
    prediction_kind = 'point_column'

    def __init__(self, input_dim, hidden_dims=(), activation="relu", dropout=None, out_dim=1,
                 squeeze=False, glorot_init=False, *, named=False, inplace=False,
                 names=None, dropout_last=True, after_dropout=None, input_dropout=None,
                 input_batch_norm=False, output_activation=None, container_name=None):
        """Configure the dense stack and its checkpoint layout.

        Named layers optionally use explicit affine names. A container name
        keeps the dense operations under a historical checkpoint prefix.
        Input batch normalization and dropout precede the dense stack.
        Hidden dropout follows activation, with an optional second activation.
        The output activation follows any squeeze of the scalar column.
        """
        if squeeze and out_dim != 1:
            raise ValueError("Squeezed point prediction requires out_dim=1")
        super().__init__()
        self.input_size = input_dim
        self.out_features = out_dim
        self.prediction_kind = "point_vector" if squeeze else "point_column"
        layers = OrderedDict()
        if input_batch_norm:
            layers["norm"] = nn.BatchNorm1d(input_dim)
        if input_dropout is not None:
            layers["dropout"] = nn.Dropout(input_dropout)
        layers.update(dense_layers(input_dim, hidden_dims, out_dim, activation, dropout,
                                   inplace, names, dropout_last, after_dropout))
        if glorot_init:
            for layer in layers.values():
                if isinstance(layer, nn.Linear):
                    glorot(layer)
        if container_name is not None:
            network = nn.Sequential(layers) if named else nn.Sequential(*layers.values())
            self.add_module(container_name, network)
        else:
            for index, (name, layer) in enumerate(layers.items()):
                self.add_module(name if named else str(index), layer)
        if squeeze:
            self.add_module("squeeze", SqueezeOutput())
        if output_activation is not None:
            self.add_module(output_activation.lower(), activation_layer(output_activation))

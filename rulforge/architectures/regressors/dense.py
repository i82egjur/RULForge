"""Configurable dense readouts and the layouts used by published presets."""
from collections import OrderedDict
import math

import torch
from torch import nn

from rulforge.architectures.components.keras_compat import glorot


class GELU(nn.Module):
    """Gaussian error linear unit activation."""
    def forward(self, x):
        """Apply the Gaussian error linear unit elementwise.

        Parameters
        ----------
        x : torch.Tensor
            Floating tensor of any shape.

        Returns
        -------
        torch.Tensor
            Activated tensor with the same shape as x.
        """
        return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


class SqueezeOutput(nn.Module):
    """Remove a singleton prediction column."""
    def forward(self, x):
        """Remove the last axis if it has size one.

        Parameters
        ----------
        x : torch.Tensor
            Tensor with a final output axis.

        Returns
        -------
        torch.Tensor
            Tensor with a final singleton axis removed when present.
        """
        return x.squeeze(-1)


def dense_layers(input_dim, hidden_dims, out_dim, activation, dropout=None,
                 inplace=False, names=None, dropout_last=True, after_dropout=None):
    """Construct affine layers in initialization order with optional hidden
    operations.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers.
    out_dim : int
        Number of output features.
    activation : str
        Activation name used after hidden affine layers.
    dropout : float or None
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``None``.
    inplace : bool
        Use in-place activation when supported. Default is ``False``.
    names : sequence of str or None
        Names used to register the constituent layers. Default is ``None``.
    dropout_last : bool
        Apply dropout after the last hidden layer as well. Default is ``True``.
    after_dropout : callable or None
        Optional factory for an additional operation after dropout. Default is
        ``None``.
    """
    if names is None:
        names = ["fc{}".format(index) for index in range(1, len(hidden_dims) + 2)]
    layers = dense_hidden_layers(input_dim, hidden_dims, activation, dropout, inplace,
                                 names, dropout_last, after_dropout)
    layers[names[-1]] = nn.Linear(hidden_dims[-1] if hidden_dims else input_dim, out_dim)
    return layers


def activation_layer(name, inplace=False):
    """Build an elementwise activation or channel-axis softmax."""
    choices = {
        "relu": lambda: nn.ReLU(inplace=inplace), "tanh": nn.Tanh,
        "gelu": GELU, "elu": nn.ELU, "selu": nn.SELU, "leakyrelu": nn.LeakyReLU,
        "sigmoid": nn.Sigmoid, "softplus": nn.Softplus, "softsign": nn.Softsign,
        "linear": nn.Sequential, "identity": nn.Sequential,
        "softmax": lambda: nn.Softmax(dim=1),
    }
    try:
        return choices[name.lower()]()
    except KeyError as error:
        raise ValueError("Unknown activation {!r}. Choose from {}".format(
            name, ", ".join(sorted(choices)))) from error


def dense_hidden_layers(input_dim, hidden_dims, activation, dropout=None, inplace=False,
                        names=None, dropout_last=True, after_dropout=None, initializer=None):
    """Construct shared dense feature layers with optional activation and dropout.

    Parameters
    ----------
    input_dim : int
        Width of the input feature vector.
    hidden_dims : sequence of int
        Widths of successive affine layers.
    activation : str, torch.nn.Module or None
        Activation applied after each affine layer.
    dropout : float or None, optional
        Drop probability after activation.
    inplace : bool, optional
        Apply the activation in place where supported.
    names : sequence of str or None, optional
        Explicit affine layer names.
    dropout_last : bool, optional
        Apply dropout after the last hidden layer.
    after_dropout : str or None, optional
        Activation applied after the optional dropout.
    initializer : callable or None, optional
        Initialize each affine layer immediately after construction.
    """
    if names is None:
        names = ["fc{}".format(index) for index in range(1, len(hidden_dims) + 1)]
    if not hidden_dims and isinstance(activation, str):
        activation_layer(activation, inplace)
    layers = OrderedDict()
    width = input_dim
    for index, hidden in enumerate(hidden_dims):
        layer = nn.Linear(width, hidden)
        layers[names[index]] = initializer(layer) if initializer is not None else layer
        if isinstance(activation, nn.Module):
            layers["activation{}".format(index + 1)] = activation
        elif activation is not None:
            layers["{}{}".format(activation.lower(), index + 1)] = activation_layer(activation, inplace)
        if dropout is not None and (dropout_last or index + 1 < len(hidden_dims)):
            layers["dropout{}".format(index + 1)] = nn.Dropout(dropout)
        if after_dropout is not None:
            layers["post_activation{}".format(index + 1)] = activation_layer(after_dropout)
        width = hidden
    return layers


class MLPHead(nn.Sequential):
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
    """

    def __init__(self, input_dim, hidden_dims=(), activation="relu", dropout=None, out_dim=1,
                 squeeze=False, glorot_init=False):
        super().__init__(*dense_layers(input_dim, hidden_dims, out_dim, activation, dropout).values())
        if glorot_init:
            for layer in self:
                if isinstance(layer, nn.Linear):
                    glorot(layer)
        if squeeze:
            if out_dim != 1:
                raise ValueError("Squeezed point prediction requires out_dim=1")
            self.add_module("squeeze", SqueezeOutput())


def dense_column(input_dim, hidden_dims=(100,), activation="relu", named=False, inplace=True, dropout=None):
    """Construct a dense point readout with a singleton prediction axis.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers. Default is ``(100,)``.
    activation : str
        Activation name used after hidden affine layers. Default is ``'relu'``.
    named : bool
        Register layers under named keys. Default is ``False``.
    inplace : bool
        Use in-place activation when supported. Default is ``True``.
    dropout : float or None
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``None``.
    """
    layers = dense_layers(input_dim, hidden_dims, 1, activation, dropout, inplace)
    return nn.Sequential(layers) if named else nn.Sequential(*layers.values())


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


class RULFailureHeads(nn.Module):
    """Predict RUL and failure probability from a shared feature vector.

    Parameters
    ----------
    input_dim : int
        Width of the shared representation.
    rul_activation : str
        Activation for the RUL readout.
    failure_activation : str
        Activation for the failure probability readout.
    glorot_init : bool
        Use Glorot uniform weights and zero biases.
    """

    def __init__(self, input_dim, rul_activation, failure_activation, glorot_init):
        super().__init__()
        self.rul = linear(input_dim, glorot_init=glorot_init)
        self.failure = linear(input_dim, glorot_init=glorot_init)
        self.rul_activation = activation_layer(rul_activation)
        self.failure_activation = activation_layer(failure_activation)

    def forward(self, x):
        """Return the RUL and failure probability columns in that order."""
        return torch.cat((self.rul_activation(self.rul(x)),
                          self.failure_activation(self.failure(x))), dim=1)


def recurrent_mlp(input_dim, dense_size1=32, dense_size2=16, dropout=0.2, sigmoid=False):
    """Construct the stacked recurrent model's point readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    dense_size1 : int or None
        Width of the corresponding hidden layer. Default is ``32``.
    dense_size2 : int or None
        Width of the corresponding hidden layer. Default is ``16``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    sigmoid : bool
        Apply a sigmoid to the scalar head output. Default is ``False``.
    """
    layers = OrderedDict((("dropout", nn.Dropout(dropout)),))
    layers.update(dense_layers(input_dim, (dense_size1, dense_size2), 1, "relu", dropout,
                               names=("fc1", "fc2", "fc_out")))
    layers["squeeze"] = SqueezeOutput()
    if sigmoid:
        layers["sigmoid"] = nn.Sigmoid()
    return nn.Sequential(layers)


def siamese_mlp(input_dim, hidden_dim=64, dropout=0.5):
    """Construct the scalar readout shared by the Siamese branches.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``64``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    """
    layers = dense_layers(input_dim, (hidden_dim,), 1, "tanh", dropout, after_dropout="relu")
    layers["squeeze"] = SqueezeOutput()
    return nn.Sequential(layers)


def contrastive_mlp(input_dim, hidden_dim, dropout, activation="ReLU"):
    """Construct the scalar readout for contrastive RUL regression.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    activation : str
        Activation name used after hidden affine layers. Default is ``'ReLU'``.
    """
    try:
        activate = getattr(nn, activation)()
    except (AttributeError, TypeError) as error:
        raise ValueError("Invalid contrastive activation {!r}".format(activation)) from error
    layers = dense_layers(input_dim, (hidden_dim, hidden_dim // 2), 1, activate, dropout,
                          dropout_last=False)
    return nn.Sequential(OrderedDict((("net", nn.Sequential(*layers.values())),
                                      ("squeeze", SqueezeOutput()))))


def koopman_mlp(prev=32, hidden_dims=(200,), dropout_p=0.2, out_dim=1):
    """Construct the dense readout operating on Koopman observables.

    Parameters
    ----------
    prev : int
        Input width of the regression head. Default is ``32``.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers. Default is ``(200,)``.
    dropout_p : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    out_dim : int
        Number of output features. Default is ``1``.
    """
    return nn.Sequential(OrderedDict((("net", MLPHead(prev, hidden_dims, "tanh", dropout_p, out_dim)),)))


def convolutional_mlp(latent_dim, dropout=0.2):
    """Construct the convolutional baseline's scalar readout.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    """
    normalization = nn.BatchNorm1d(latent_dim)
    layers = dense_layers(latent_dim, (latent_dim // 2,), 1, "relu", dropout, inplace=True)
    return nn.Sequential(OrderedDict((
        ("layers", nn.Sequential(normalization, *layers.values())),
        ("squeeze", SqueezeOutput()),
    )))

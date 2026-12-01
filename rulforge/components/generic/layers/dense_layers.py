from collections import OrderedDict
from torch import nn
from rulforge.components.generic.layers.gelu import GELU


class DenseLayers:
    @staticmethod
    def dense_layers(input_dim, hidden_dims, out_dim, activation, dropout=None,
                     inplace=False, names=None, dropout_last=True, after_dropout=None,
                     *, bias=True, initializer=None):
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
        after_dropout : str or None
            Optional factory for an additional operation after dropout. Default is
            ``None``.
        """
        if names is None:
            names = ["fc{}".format(index) for index in range(1, len(hidden_dims) + 2)]
        layers = DenseLayers.dense_hidden_layers(input_dim, hidden_dims, activation, dropout, inplace,
                                     names, dropout_last, after_dropout, initializer, bias=bias)
        layer = nn.Linear(hidden_dims[-1] if hidden_dims else input_dim, out_dim, bias=bias)
        layers[names[-1]] = initializer(layer) if initializer is not None else layer
        return layers

    @staticmethod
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

    @staticmethod
    def dense_hidden_layers(input_dim, hidden_dims, activation, dropout=None, inplace=False,
                            names=None, dropout_last=True, after_dropout=None, initializer=None, *, bias=True):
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
            DenseLayers.activation_layer(activation, inplace)
        layers = OrderedDict()
        width = input_dim
        for index, hidden in enumerate(hidden_dims):
            layer = nn.Linear(width, hidden, bias=bias)
            layers[names[index]] = initializer(layer) if initializer is not None else layer
            if isinstance(activation, nn.Module):
                layers["activation{}".format(index + 1)] = activation
            elif activation is not None:
                layers["{}{}".format(activation.lower(), index + 1)] = DenseLayers.activation_layer(activation, inplace)
            if dropout is not None and (dropout_last or index + 1 < len(hidden_dims)):
                layers["dropout{}".format(index + 1)] = nn.Dropout(dropout)
            if after_dropout is not None:
                layers["post_activation{}".format(index + 1)] = DenseLayers.activation_layer(after_dropout)
            width = hidden
        return layers


dense_layers = DenseLayers.dense_layers
activation_layer = DenseLayers.activation_layer
dense_hidden_layers = DenseLayers.dense_hidden_layers

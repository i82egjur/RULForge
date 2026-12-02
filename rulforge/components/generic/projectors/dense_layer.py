"""Dense representation and sequence projections."""

from torch import nn
from rulforge.components.generic.layers.dense_layers import activation_layer, dense_layers
from rulforge.components.generic.layers.initialization import glorot
from rulforge.components.generic.projectors.base import BaseProjector


class DenseProjection(nn.Sequential, BaseProjector):
    """Apply an affine map or MLP on the final axis of vectors or sequences.

    Hidden layers use affine, activation, then dropout. The final affine
    may have its own activation and dropout. `normalization="layer"` applies
    LayerNorm after the last affine, before the output activation.

    Parameters
    ----------
    input_dim, output_dim : int
        Incoming and outgoing feature widths.
    hidden_dims : sequence of int, optional
        Widths of hidden affine layers, in order. An empty sequence leaves
        the final affine as the only learned dense transformation.
    activation, output_activation : str or None, optional
        Activation name for hidden and final layers respectively.
    dropout, output_dropout : float or None, optional
        Hidden and final dropout probabilities.
    bias, glorot_init, inplace : bool, optional
        Affine biases, Glorot weight initialization and in-place activation
        where supported.
    normalization : {'layer'} or None, optional
        Apply final LayerNorm before output activation when requested.
    """

    input_kind = ("vector", "sequence", "transformer_vector", "masked_sequence")
    output_kind = "same"

    def __init__(self, input_dim, output_dim, hidden_dims=(), activation="relu", dropout=None,
                 *, bias=True, glorot_init=False, inplace=False, output_activation=None,
                 output_dropout=None, normalization=None):
        if normalization not in (None, "layer"):
            raise ValueError("normalization must be None or 'layer'")
        layers = list(dense_layers(
            input_dim, hidden_dims, output_dim, activation, dropout, inplace,
            bias=bias, initializer=glorot if glorot_init else None,
        ).values())
        if normalization == "layer":
            layers.append(nn.LayerNorm(output_dim))
        if output_activation is not None:
            layers.append(activation_layer(output_activation, inplace))
        if output_dropout is not None:
            layers.append(nn.Dropout(output_dropout))
        super().__init__(*layers)
        self.input_size = input_dim
        self.output_size = output_dim

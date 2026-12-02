from torch import nn
from rulforge.components.generic.layers.dense_layers import dense_hidden_layers
from rulforge.components.generic.layers.initialization import glorot
from rulforge.components.generic.projectors.base import BaseProjector


class SequenceProjection(nn.Sequential, BaseProjector):
    """Project a flat vector to a fixed time-by-channel sequence.

    Parameters
    ----------
    input_size : int
        Width of the incoming feature vector.
    hidden_size : tuple of int
        Output time and channel widths.
    dropout : float or None
        Drop probability after dense activation.
    """

    input_kind = "vector"
    output_kind = "sequence"

    def __init__(self, input_size, hidden_size, dropout=None):
        self.hidden_size = tuple(hidden_size)
        if len(self.hidden_size) != 2 or any(type(width) is not int or width < 1 for width in self.hidden_size):
            raise ValueError("hidden_size must contain positive time and feature widths")
        self.input_size = input_size
        self.output_size = self.hidden_size[1]
        layers = dense_hidden_layers(input_size, (hidden_size[0] * hidden_size[1],), "relu",
                                    dropout, initializer=glorot)
        super().__init__(*layers.values())

    def forward(self, x):
        """Transform the encoded representation.

        Parameters
        ----------
        x : torch.Tensor
            Feature vectors of shape (batch, input_size).

        Returns
        -------
        torch.Tensor
            Projected sequences of shape (batch, time, channels).
        """
        return super().forward(x).reshape(x.size(0), *self.hidden_size)

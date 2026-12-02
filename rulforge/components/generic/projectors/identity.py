"""Representation transformations between encoders and their consumers."""

from torch import nn
from rulforge.components.generic.projectors.base import BaseProjector


class Identity(nn.Sequential, BaseProjector):
    """Pass a representation through unchanged, including structured values."""

    input_kind = None
    output_kind = "same"
    _is_identity = True

    def __init__(self):
        super().__init__()

    def forward(self, input):
        """Return the input without changing its layout or values.

        Parameters
        ----------
        input : object
            Tensor, recurrent state or structured representation.

        Returns
        -------
        object
            The input object with its original shape and identity.
        """
        return input

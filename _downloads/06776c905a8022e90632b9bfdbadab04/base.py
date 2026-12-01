"""Decode a declared representation into the declared output."""
from abc import ABC, abstractmethod

from torch import nn


class BaseDecoder(nn.Module, ABC):
    """Decode a declared representation into the declared output.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    input_kind: str
    output_kind: str

    @abstractmethod
    def forward(self, *inputs):
        """Apply the decoder to its declared inputs.

        Parameters
        ----------
        inputs : tuple
            Inputs required by the concrete implementation in its declared layout.

        Returns
        -------
        object
            Decoded value in the declared output representation.
        """

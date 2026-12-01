"""Encode model inputs into the declared representation."""

from abc import ABC, abstractmethod

from torch import nn


class BaseEncoder(nn.Module, ABC):
    """Encode model inputs into the declared representation.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    # The layout of the external input, before any internal operations.
    input_layout = "time_major"
    output_kind: str

    @abstractmethod
    def forward(self, *inputs):
        """Apply the encoder to its declared inputs.

        Parameters
        ----------
        inputs : tuple
            Inputs required by the concrete implementation in its declared layout.

        Returns
        -------
        object
            Encoded value in the declared output representation.
        """

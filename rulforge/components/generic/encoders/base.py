"""Encode model inputs into the declared representation."""

from abc import ABC, abstractmethod

from torch import nn


class BaseEncoder(nn.Module, ABC):
    """Encode model inputs into the declared representation.

    A concrete encoder accepts sensor windows of shape (batch, time, channels)
    and declares ``output_kind`` and a positive ``output_size`` for composition.
    A network with a different sensor layout may declare ``input_layout``
    so a compatible consumer can transpose its input. The output contract
    specifies the statistical meaning and shape of every returned value.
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

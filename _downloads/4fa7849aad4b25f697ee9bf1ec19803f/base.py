"""Contract for native representation transformations."""
from abc import ABC, abstractmethod

from torch import nn


class BaseProjector(nn.Module, ABC):
    """Transform one representation and optionally declare its geometry.

    A representation may be a tensor or a structured value. A stage can
    declare input_kind, input_size, output_kind and output_size for pipeline
    validation. External stages can expose the same metadata independently.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    @abstractmethod
    def forward(self, encoded):
        """Return the transformed representation.

        Parameters
        ----------
        encoded : object
            Representation accepted by the implementing projector.

        Returns
        -------
        object
            Representation with the layout and width declared by the projector.
        """

    @staticmethod
    def temporal_sequence(encoded):
        """Return values from a tensor or an unpacked PyTorch recurrent result.

        Parameters
        ----------
        encoded : torch.Tensor or tuple
            Batch-first feature sequence or a recurrent result containing it.

        Returns
        -------
        torch.Tensor
            First element of a recurrent tuple or the supplied feature tensor.
        """
        return encoded[0] if isinstance(encoded, tuple) else encoded

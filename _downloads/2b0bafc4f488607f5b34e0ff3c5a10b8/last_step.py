"""Readouts of recurrent states and temporal feature sequences."""

from rulforge.components.generic.projectors.sequence_kinds import SEQUENCE_KINDS
from rulforge.components.generic.projectors.base import BaseProjector


class LastStep(BaseProjector):
    """Select time index -1 from a batch-first sequence, including padding.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    input_kind = SEQUENCE_KINDS
    _preserves_width = True
    output_kind = "vector"

    def forward(self, encoded):
        """Transform the encoded representation.

        Parameters
        ----------
        encoded : torch.Tensor or tuple
            Batch-first feature sequence or a recurrent result containing it.

        Returns
        -------
        torch.Tensor
            Final time slice of shape (batch, features).
        """
        return self.temporal_sequence(encoded)[:, -1, :]


temporal_sequence = BaseProjector.temporal_sequence

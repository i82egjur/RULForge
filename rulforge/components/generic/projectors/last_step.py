"""Readouts of recurrent states and temporal feature sequences."""

from rulforge.components.generic.projectors.sequence_kinds import SEQUENCE_KINDS
from rulforge.components.generic.projectors.base import BaseProjector


class LastStep(BaseProjector):
    """Select time index -1 from a batch-first sequence, including padding.
    """

    input_kind = SEQUENCE_KINDS
    _preserves_width = True
    output_kind = "vector"

    def forward(self, encoded):
        """Transform the encoded representation.

        Parameters
        ----------
        encoded : torch.Tensor or tuple
            Sequence of shape (batch, time, features) or a recurrent result containing it.

        Returns
        -------
        torch.Tensor
            Final time slice of shape (batch, features).
        """
        return self.temporal_sequence(encoded)[:, -1, :]


temporal_sequence = BaseProjector.temporal_sequence

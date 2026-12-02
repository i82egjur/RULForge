import torch
from typing import NamedTuple, Optional, Union
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence


class MaskedLSTMOutput(NamedTuple):
    """Masked recurrence with states in batch order.

    When packed, sequence entries are in compacted time and sorted batch
    order. `sorted_indices` maps from packed rows to original batch rows.
    The Boolean mask and lengths describe the original batch and time axes.
    """

    sequence: Union[torch.Tensor, PackedSequence]
    states: tuple
    mask: torch.Tensor
    lengths: torch.Tensor
    sorted_indices: Optional[torch.Tensor]


    def aligned_sequence(self):
        """Restore (batch, time, features), filling invalid positions with zero."""
        if self.sorted_indices is None:
            return self.sequence
        compact, _ = pad_packed_sequence(self.sequence, batch_first=True, total_length=self.mask.size(1))
        restored = compact.index_select(0, self.sorted_indices.sort()[1])
        indices = (self.mask.long().cumsum(1) - 1).clamp(min=0)
        aligned = restored.gather(1, indices.unsqueeze(-1).expand_as(restored))
        return aligned.masked_fill(self.mask.unsqueeze(-1).eq(0), 0)

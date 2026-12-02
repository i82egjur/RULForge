from torch import nn
from rulforge.components.generic.projectors.sequence_kinds import SEQUENCE_KINDS
from rulforge.components.generic.projectors.base import BaseProjector


class TemporalAverage(BaseProjector):
    """Average time over a channel-first map or batch-first sequence.

    The default layout is (batch, channels, time). For time-major recurrent
    outputs set `time_dim=1`. With `bins` use adaptive average pooling over
    time, preserving the time dimension. No validity mask is applied.

    Parameters
    ----------
    time_dim : int
        Time axis, either -1 for channel-first maps or 1 for batch-first sequences.
    bins : int or None
        Number of pooled steps, or None to remove the time axis by averaging.
    """

    _preserves_width = True
    output_kind = "vector"

    def __init__(self, time_dim=-1, bins=None):
        super().__init__()
        if time_dim not in (-1, 1):
            raise ValueError("time_dim must be -1 (channel first) or 1 (time major)")
        self.time_dim = time_dim
        self.input_kind = ("channel_first_sequence",) if time_dim == -1 else (*SEQUENCE_KINDS, "graph_nodes")
        self.pool = nn.AdaptiveAvgPool1d(bins) if bins is not None else None
        if bins is not None:
            self.output_kind = "channel_first_sequence" if time_dim == -1 else "sequence"

    def forward(self, encoded):
        """Transform the encoded representation.

        Parameters
        ----------
        encoded : torch.Tensor or tuple
            Temporal features in the layout declared by time_dim.

        Returns
        -------
        torch.Tensor
            Pooled features. Without bins the output has shape (batch, features).
        """
        x = self.temporal_sequence(encoded)
        # Historical TemporalAverage objects have no instance attributes.
        dim = getattr(self, "time_dim", -1)
        pool = getattr(self, "pool", None)
        if pool is None:
            return x.mean(dim=dim)
        return pool(x) if dim == -1 else pool(x.transpose(1, 2)).transpose(1, 2)

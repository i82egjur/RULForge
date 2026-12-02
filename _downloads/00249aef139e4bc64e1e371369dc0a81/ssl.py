"""Learn CNN features from within-run time gaps, then regress on observed RUL."""

from ..._paired_cnn_method import _PairedCNNMethod
from ..._paired_plan import pair_distance_plan


class SSL(_PairedCNNMethod):
    """Learn CNN features from within-run time gaps, then regress on observed RUL."""

    _preset = "ssl"
    _stages = staticmethod(pair_distance_plan)

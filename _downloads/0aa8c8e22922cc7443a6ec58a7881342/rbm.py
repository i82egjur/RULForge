"""Pretrain a convolutional RBM and transfer its filters to a supervised CNN."""

from ..._paired_cnn_method import _PairedCNNMethod
from .._energy_plan import contrastive_divergence_plan


class RBM(_PairedCNNMethod):
    """Pretrain a convolutional RBM and transfer its filters to a supervised CNN."""

    _preset = "rbm"
    _stages = staticmethod(contrastive_divergence_plan)

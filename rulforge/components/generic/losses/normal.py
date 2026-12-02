"""Shape contract shared by elementwise Gaussian training scores."""
from rulforge.components.generic.losses.base import BaseLoss


def normal_targets(mean, std, target):
    """Align one target per location and scale without broadcasting."""
    if mean.numel() != target.numel():
        raise ValueError("Expected one Gaussian mean and scale per target")
    BaseLoss.matching(mean, std)
    return target.reshape_as(mean)

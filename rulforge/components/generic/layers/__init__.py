"""Reusable neural layers and convenience imports for representation projectors."""
__all__ = [
    "LastState", "LastStep", "TemporalAverage", "SelfAttentionPooling",
    "DenseProjection", "GaussianProjection", "ProjectionHead", "SequenceProjection",
]


def __getattr__(name):
    if name in __all__:
        from rulforge.components.generic import projectors as projector

        return getattr(projector, name)
    raise AttributeError(name)

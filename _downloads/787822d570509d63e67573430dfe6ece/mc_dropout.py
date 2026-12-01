"""Enable stochastic dropout without updating normalization statistics."""

from contextlib import contextmanager

from torch import nn

from rulforge.core.inference.modes import evaluation_mode


DROPOUT_LAYERS = tuple(getattr(nn, name) for name in
                       ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "FeatureAlphaDropout")
                       if hasattr(nn, name))


@contextmanager
def dropout_inference(model):
    """Enable explicit dropout layers for prediction and restore model modes."""
    with evaluation_mode(model):
        for module in model.modules():
            if isinstance(module, DROPOUT_LAYERS):
                module.training = True
        yield

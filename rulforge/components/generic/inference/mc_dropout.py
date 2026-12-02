"""Enable stochastic dropout without updating normalization statistics."""

from contextlib import contextmanager

from torch import nn

from rulforge.core.inference.modes import evaluation_mode


DROPOUT_LAYERS = tuple(getattr(nn, name) for name in
                       ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "FeatureAlphaDropout")
                       if hasattr(nn, name))


@contextmanager
def dropout_inference(model):
    """Enable explicit dropout layers for prediction and restore model modes.

    Parameters
    ----------
    model : torch.nn.Module
        Network whose explicit dropout modules are enabled inside the context.

    Returns
    -------
    None
        The context yields no value and restores the original training flags on exit.
    """
    with evaluation_mode(model):
        for module in model.modules():
            if isinstance(module, DROPOUT_LAYERS):
                module.training = True
        yield

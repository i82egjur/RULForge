"""Temporarily put a model in evaluation mode."""

from contextlib import contextmanager


@contextmanager
def evaluation_mode(model):
    """Evaluate a model and restore each submodule's prior training flag."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training

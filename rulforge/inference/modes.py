"""Temporarily control model evaluation and dropout flags."""
from contextlib import contextmanager

import torch


DROPOUT_LAYERS = tuple(getattr(torch.nn, name) for name in
                 ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "FeatureAlphaDropout")
                 if hasattr(torch.nn, name))


class InferenceMode:
    @staticmethod
    @contextmanager
    def inference_mode(model, dropout=False):
        """Temporarily evaluate a model, with optional stochastic dropout.

        Parameters
        ----------
        model : torch.nn.Module
            Module whose training flags will be restored on exit.
        dropout : bool, optional
            Enable explicit dropout while normalization stays in evaluation mode.
        """
        modes = [(module, module.training) for module in model.modules()]
        try:
            model.eval()
            if dropout:
                for module, _ in modes:
                    if isinstance(module, DROPOUT_LAYERS):
                        module.training = True
            yield
        finally:
            for module, training in modes:
                module.training = training


inference_mode = InferenceMode.inference_mode

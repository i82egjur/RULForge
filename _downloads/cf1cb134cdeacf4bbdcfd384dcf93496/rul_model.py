"""Shared prediction contracts and encoder/projector composition."""

from abc import ABC, abstractmethod

from torch import nn


class BaseRULModel(nn.Module, ABC):
    """Predict RUL from the same representation exposed for analysis."""

    def forward(self, x):
        """Return the prediction produced by the model's representation readout."""
        return self.predict_with_representation(x)[0]

    @abstractmethod
    def predict_with_representation(self, x):
        """Return a prediction and the representation used to produce it."""

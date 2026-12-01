"""Shared prediction contracts and encoder/projector composition."""

from abc import ABC, abstractmethod

from torch import nn


class BaseRULModel(nn.Module, ABC):
    """Predict RUL from the same representation exposed for analysis.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    def forward(self, x):
        """Return the prediction produced by the model's representation readout.

        Parameters
        ----------
        x : torch.Tensor
            Sensor input accepted by the network implementation.

        Returns
        -------
        object
            Prediction from the implementation's representation readout.
        """
        return self.predict_with_representation(x)[0]

    @abstractmethod
    def predict_with_representation(self, x):
        """Return a prediction and the representation used to produce it.

        Parameters
        ----------
        x : torch.Tensor
            Sensor input accepted by the network implementation.

        Returns
        -------
        tuple
            Prediction and the representation used to generate it.
        """

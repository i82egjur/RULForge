"""Map a declared input representation to the declared prediction."""
from abc import ABC, abstractmethod

from torch import nn


class BaseRegressor(nn.Module, ABC):
    """Map a declared input representation to the declared prediction.

    Parameters
    ----------
    args : tuple
        Inherited module initialization arguments. This contract defines no positional options.
    kwargs : dict
        Inherited module initialization keywords. This contract defines no keyword options.
    """

    input_kind: str
    prediction_kind: str

    @abstractmethod
    def forward(self, *inputs):
        """Apply the regressor to its declared inputs.

        Parameters
        ----------
        inputs : tuple
            Inputs required by the concrete implementation in its declared layout.

        Returns
        -------
        object
            Forecast in the declared prediction format.
        """

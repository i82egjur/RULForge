from torch import nn
from torch.nn import functional as F
from rulforge.components.generic.regressors.base import BaseRegressor


class PositiveGaussianHead(BaseRegressor):
    """Predict positive Gaussian location and scale from a single affine readout.

    Parameters
    ----------
    input_dim : int
        Width of the encoder vector.
    minimum : float, optional
        Lower bound applied after softplus to both outputs.

    References
    ----------
    Basora et al. (2024). https://doi.org/10.1016/j.ress.2024.110513
    """

    input_kind = 'vector'
    prediction_kind = 'normal_column'
    def __init__(self, input_dim, minimum=1e-9):
        super().__init__()
        if not 0 < minimum < float("inf"):
            raise ValueError("PositiveGaussianHead requires a positive finite minimum")
        self.linear = nn.Linear(input_dim, 2)
        self.minimum = minimum

    def forward(self, x):
        """Return two (batch, 1) tensors containing location and standard deviation.

        Parameters
        ----------
        x : torch.Tensor
            One encoder vector per observation, shaped (batch, input_dim).

        Returns
        -------
        tuple of torch.Tensor
            Positive location and scale columns, each shaped (batch, 1).
        """
        output = F.softplus(self.linear(x)).clamp_min(self.minimum)
        return output.split(1, dim=-1)

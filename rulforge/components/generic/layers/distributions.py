"""Shared neural parameterization of Gaussian distributions."""
from torch import nn
from torch.nn import functional as F

from rulforge.components.generic.decoders.base import BaseDecoder
from rulforge.components.generic.regressors.base import BaseRegressor


def projected_diagonal_variance(scale, weights):
    """Project independent Gaussian coordinates onto one weighted scalar."""
    return (scale ** 2 * weights ** 2).sum(dim=-1)


class GaussianNet(BaseRegressor, BaseDecoder):
    """MLP with Gaussian mean and positive scale outputs.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_dim : int
        Number of output features.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    """

    input_kind = 'vector'
    prediction_kind = 'normal_column'
    output_kind = 'gaussian_parameters'
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.input_size = input_dim
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, output_dim)
        self.sigma = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """Return the mean and positive scale of each Gaussian output.

        Parameters
        ----------
        x : torch.Tensor
            Floating values of shape (..., input_dim).

        Returns
        -------
        tuple of torch.Tensor
            Location and positive scale, both (..., output_dim).
        """
        h = self.net(x)
        return self.mu(h), F.softplus(self.sigma(h)) + 1e-4

"""Gaussian prediction using Flipout dense layers."""
from torch.nn import functional as F

from rulforge.components.distributions import softplus_scale

from rulforge.components.direct_regression.variational.linear_flipout import LinearFlipout
from rulforge.components.generic.regressors.base import BaseRegressor


class BayesianHead(BaseRegressor):
    """Flipout regression head with Gaussian observation outputs.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    dense_size1 : int or None
        Width of the corresponding hidden layer. Default is ``32``.
    dense_size2 : int or None
        Width of the corresponding hidden layer. Default is ``16``.
    min_std : float
        Positive standard deviation floor for the predictive head. Default is
        ``0.0001``.
    flipout : mapping or None
        Options forwarded to the Flipout affine layers. Default is ``None``.
    """

    input_kind = 'vector'
    prediction_kind = 'normal_column'
    def __init__(self, input_dim, dense_size1=32, dense_size2=16, min_std=1e-4, flipout=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        flipout = flipout or {}
        self.fc1 = LinearFlipout(input_dim, dense_size1, **flipout)
        self.fc2 = LinearFlipout(dense_size1, dense_size2, **flipout)
        self.fc_out = LinearFlipout(dense_size2, 2, **flipout)
        self.min_std = min_std

    def forward(self, x, sample=True):
        """Predict normalized Gaussian location and standard deviation.

        Parameters
        ----------
        x : torch.Tensor
            Floating latent input of shape (batch, input_dim).
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        tuple of torch.Tensor
            Conditional location and positive standard deviation, both (batch, 1).
        """
        x = F.relu(self.fc1(x, sample))
        x = F.relu(self.fc2(x, sample))
        output = self.fc_out(x, sample)
        return output[:, 0:1], softplus_scale(output[:, 1:2], self.min_std)

    def kl_loss(self):
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        return self.fc1.kl_loss() + self.fc2.kl_loss() + self.fc_out.kl_loss()

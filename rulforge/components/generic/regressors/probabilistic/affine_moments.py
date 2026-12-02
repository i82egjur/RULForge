import torch
from rulforge.components.generic.regressors.deterministic.mlp.mlp import MLPHead
from rulforge.components.generic.regressors.base import BaseRegressor


class AffineMomentHead(BaseRegressor):
    """Predict RUL or propagate diagonal Gaussian moments through an affine
    readout.

    Parameters
    ----------
    input_dim : int
        Input width of the regression head.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers. Default is ``(32, 16)``.
    out_dim : int
        Number of output features. Default is ``1``.
    """

    input_kind = 'vector'
    prediction_kind = 'point_column'
    def __init__(self, input_dim, hidden_dims=(32, 16), out_dim=1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.input_size = input_dim
        self.out_features = out_dim
        self.net = MLPHead(input_dim, hidden_dims, activation=None, out_dim=out_dim)

    def distribution_parameters(self, mu, std):
        """Propagate diagonal Gaussian moments through the affine chain.

        Parameters
        ----------
        mu : torch.Tensor
            Floating Gaussian location tensor.
        std : torch.Tensor
            Positive Gaussian standard deviation tensor, aligned with the location.

        Returns
        -------
        tuple of torch.Tensor
            Predictive location and scale for the default single-column head, with
            the final latent axis removed.
        """
        mean = self.net(mu).squeeze(-1)
        weight = self.net[0].weight
        for layer in list(self.net)[1:]:
            weight = torch.mm(layer.weight, weight)
        sigma = torch.norm(std * weight.squeeze(0), p=2, dim=-1)
        return mean, sigma

    def forward(self, z):
        """Apply the affine RUL readout to latent samples.

        Parameters
        ----------
        z : torch.Tensor
            Floating-point latent values.

        Returns
        -------
        torch.Tensor
            Predicted RUL values with the leading axes of z and a final axis of
            size out_dim.
        """
        return self.net(z)

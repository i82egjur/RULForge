"""Gaussian outputs and moment propagation through a regression head."""
import torch
from torch import nn
from torch.nn import functional as F

from .dense import MLPHead


class GaussianRegressionHead(nn.Module):
    """Map latent location and diffusion to Gaussian RUL moments.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """
    def __init__(self, input_dim):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def location(self, mu):
        """Project the latent Gaussian location to point RUL.

        Parameters
        ----------
        mu : torch.Tensor
            Floating Gaussian location tensor.

        Returns
        -------
        torch.Tensor
            RUL location with the final latent axis removed.
        """
        return self.linear(mu).squeeze(-1)

    def projected_diffusion(self, scale):
        """Project independent diffusion into the RUL variance rate.

        Parameters
        ----------
        scale : float
            Multiplicative factor converting normalized RUL values to their
            original units.

        Returns
        -------
        torch.Tensor
            Variance per unit time with the final latent axis removed.
        """
        return (scale ** 2 * self.linear.weight.squeeze(0) ** 2).sum(dim=-1)

    def forward(self, mu, sigma):
        """Propagate diagonal Gaussian moments through the scalar affine readout.

        Parameters
        ----------
        mu : torch.Tensor
            Floating Gaussian location tensor.
        sigma : torch.Tensor
            Positive Gaussian standard deviation tensor, aligned with the location.

        Returns
        -------
        tuple of torch.Tensor
            Location and standard deviation, with the final latent axis removed.
        """
        weights = self.linear.weight.squeeze(0)
        variance = (sigma.pow(2) * weights.pow(2)).sum(dim=-1)
        return self.location(mu), variance.clamp_min(1e-8).sqrt()


class GaussianNet(nn.Module):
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
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        """See the class documentation for initialization parameters."""
        super().__init__()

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


class RegressorHead(nn.Module):
    """Predict RUL or propagate diagonal Gaussian moments through an affine
    readout.

    Parameters
    ----------
    prev : int
        Input width of the regression head.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers. Default is ``(32, 16)``.
    dropout_p : float
        Legacy setting retained in the constructor. The head is an affine
        chain. Default is ``0.2``.
    out_dim : int
        Number of output features. Default is ``1``.
    """
    def __init__(self, prev, hidden_dims=(32, 16), dropout_p=0.2, out_dim=1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        # dropout_p is retained for historical configurations. The chain is affine.
        self.net = MLPHead(prev, hidden_dims, activation=None, out_dim=out_dim)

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


class PositiveGaussianHead(nn.Module):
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
    def __init__(self, input_dim, minimum=1e-9):
        super().__init__()
        if not 0 < minimum < float("inf"):
            raise ValueError("PositiveGaussianHead requires a positive finite minimum")
        self.linear = nn.Linear(input_dim, 2)
        self.minimum = minimum

    def forward(self, x):
        """Return two (batch, 1) tensors containing location and standard deviation."""
        output = F.softplus(self.linear(x)).clamp_min(self.minimum)
        return output.split(1, dim=-1)

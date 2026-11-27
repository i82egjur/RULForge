"""Trainable projections and conditioned operators for Koopman dynamics."""
import torch
from torch import nn


class ConditionedOperator(nn.Sequential):
    """Map degradation controls to parameters for a Koopman operator.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    """
    def __init__(self, input_dim, hidden_dim=128):
        """See the class documentation for initialization parameters."""
        super().__init__(nn.Linear(input_dim, hidden_dim), nn.SELU(inplace=True),
                         nn.Linear(hidden_dim, hidden_dim), nn.SELU(inplace=True),
                         nn.Linear(hidden_dim, hidden_dim), nn.SELU(inplace=True),
                         nn.Linear(hidden_dim, input_dim * input_dim))


class LatentProjection(nn.Module):
    """Project latent states into observable Koopman coordinates.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates. Default is ``32``.
    koopman_dim : int
        Number of Koopman observable coordinates. Default is ``32``.
    """
    def __init__(self, latent_dim=32, koopman_dim=32):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.net = nn.Linear(
            latent_dim,
            koopman_dim
        )

    def forward(self, y):
        """Map latent coordinates into Koopman observable space.

        Parameters
        ----------
        y : torch.Tensor
            Targets or conditioning values for the observations in the batch.

        Returns
        -------
        torch.Tensor
            Observable coordinates with the same leading axes and final width
            koopman_dim.
        """
        return self.net(y)


class KoopmanOperator(nn.Module):
    """Evolve an observable using a learned linear operator.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates. Default is ``32``.
    """
    def __init__(self, latent_dim=32):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.linear = nn.Linear(
            latent_dim,
            latent_dim,
            bias=False
        )

        # K inicialmente igual a la identidad
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.eye(latent_dim)
            )

    def forward(self, z):
        """Apply one step of learned linear dynamics.

        Parameters
        ----------
        z : torch.Tensor
            Floating-point latent values.

        Returns
        -------
        torch.Tensor
            Next observables with the same shape as z.
        """
        return self.linear(z)

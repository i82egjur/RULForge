"""Trainable projections and conditioned operators for Koopman dynamics."""

import torch
from torch import nn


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

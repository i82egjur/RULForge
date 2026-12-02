from torch import nn
from rulforge.components.generic.projectors.base import BaseProjector


class LatentProjection(BaseProjector):
    """Project latent states into observable Koopman coordinates.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates. Default is ``32``.
    koopman_dim : int
        Number of Koopman observable coordinates. Default is ``32``.
    """
    input_kind = ("vector", "sequence")
    output_kind = "same"

    def __init__(self, latent_dim=32, koopman_dim=32):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.input_size = latent_dim
        self.output_size = koopman_dim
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

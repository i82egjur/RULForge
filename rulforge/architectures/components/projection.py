"""Dense projection heads for contrastive representation learning."""
import torch
from torch import nn


class ProjectionHead(nn.Module):
    """Two-layer projection into the space used by a contrastive objective.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    proj_dim : int
        Width of the projection, if specified. Default is ``32``.
    hidden_dim : int
        Width of the hidden representation. Default is ``None``.
    """
    def __init__(
        self,
        input_dim: int,
        proj_dim: int = 32,
        hidden_dim: int = None
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()
        hidden = hidden_dim or (input_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project each example to its contrastive embedding.

        Parameters
        ----------
        x : torch.Tensor
            Floating vectors of shape (batch, input_dim).

        Returns
        -------
        torch.Tensor
            Contrastive vectors of shape (batch, proj_dim).
        """
        return self.net(x)

import torch

from rulforge.components.generic.projectors.base import BaseProjector
from rulforge.components.generic.projectors.dense_layer import DenseProjection


class ProjectionHead(BaseProjector):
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
    input_kind = "vector"
    output_kind = "vector"

    def __init__(
        self,
        input_dim: int,
        proj_dim: int = 32,
        hidden_dim: int = None
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()
        hidden = hidden_dim or (input_dim // 2)
        self.net = DenseProjection(input_dim, proj_dim, (hidden,), inplace=True)
        self.input_size = input_dim
        self.output_size = proj_dim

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

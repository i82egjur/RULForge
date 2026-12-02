from torch import nn
from rulforge.components.direct_regression.architectures.graph.components.construction import dot_graph_construction


class Dot_Graph_Construction_weights(nn.Module):
    """Learn a projection for dot-product adjacency.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """
    def __init__(self, input_dim):
        """Initialize the Dot Graph Construction weights component.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        """
        super().__init__()
        self.mapping = nn.Linear(input_dim, input_dim)

    def forward(self, node_features):
        """Construct graph weights from the projected node features.

        Parameters
        ----------
        node_features : torch.Tensor
            Floating node feature vectors with shape (batch, nodes, features).

        Returns
        -------
        torch.Tensor
            Dot-product adjacency of shape (batch, nodes, nodes).
        """
        return dot_graph_construction(self.mapping(node_features))

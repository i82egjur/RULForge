import torch
from rulforge.core.distances import euclidean_distance
import torch.nn as nn


class construct_graph(nn.Module):
    """Build a learned distance adjacency for adaptive temporal graph
    convolution.

    Parameters
    ----------
    num_features : int
        Number of features represented per observation.
    """
    def __init__(self, num_features):
        """Initialize the construct graph component.

        Parameters
        ----------
        num_features : int
            Number of features represented per observation.
        """
        super(construct_graph, self).__init__()
        self.P = nn.Linear(num_features, num_features, bias=False)

    def forward(self, X):
        """Calculate the learned adaptive graph weights for each input window.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor-node features of shape (batch, nodes, num_features).

        Returns
        -------
        torch.Tensor
            Adjacency weights of shape (batch, nodes, nodes).
        """
        bs, N, f = X.size()
        X_flat = X.view(bs, N, f)
        P_X = self.P(X_flat)
        distances = euclidean_distance(P_X.unsqueeze(1), P_X.unsqueeze(2))
        adj_matrix = torch.exp(-distances)  # Gaussian Kernel
        return adj_matrix

import torch
import torch.nn as nn


class GINLayer(nn.Module):
    """Apply graph isomorphism aggregation and projection.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    """
    def __init__(self, input_dim, hidden_dim):
        """See the class documentation for initialization parameters."""
        super(GINLayer, self).__init__()
        self.eps = nn.Parameter(torch.Tensor([0]))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, adj):
        # x is (bs, N, f)
        # adj is (bs, N, N)
        """Aggregate the adjacency-weighted node features and project them.

        Parameters
        ----------
        x : torch.Tensor
            Floating node features of shape (batch, nodes, features).
        adj : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Updated nodes of shape (batch, nodes, hidden_dim).
        """
        x_in = x
        adj_in = adj

        out = torch.bmm(adj_in, x_in) + (1 + self.eps) * x_in
        out = self.mlp(out)
        return out

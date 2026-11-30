import torch
import torch.nn as nn


class GNNLayer(nn.Module):
    """Exchange learned messages between sensor features at each time step.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_dim : int
        Number of output features.
    """
    def __init__(self, input_dim, output_dim):
        """See the class documentation for initialization parameters."""
        super(GNNLayer, self).__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * input_dim, output_dim),
            nn.ReLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(input_dim + output_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        """Compute graph attention across sensors at every time step.

        Parameters
        ----------
        x : torch.Tensor
            Floating features of shape (batch, time, sensors, input_dim).

        Returns
        -------
        torch.Tensor
            Graph-updated features of shape (batch, time, sensors, output_dim).
        """
        _, _, N, _ = x.size()

        # Prepare the node pairs
        x_i = x.unsqueeze(3).repeat(1, 1, 1, N, 1)
        x_j = x.unsqueeze(2).repeat(1, 1, N, 1, 1)

        # Concatenate the pairs
        edge_features = torch.cat([x_i, x_j], dim=-1)

        # Apply the edge MLP
        edge_features = self.edge_mlp(edge_features)

        # Sum edge features for each node
        edge_sum = edge_features.sum(dim=3)

        # Concatenate with original node features
        node_features = torch.cat([x, edge_sum], dim=-1)

        # Apply the node MLP
        node_features = self.node_mlp(node_features)

        return node_features

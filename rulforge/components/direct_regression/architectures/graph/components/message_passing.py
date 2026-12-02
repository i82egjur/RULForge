import torch
from torch import nn
from torch.nn import functional as F


class MessagePassing(nn.Module):
    """Project messages at each adjacency power and aggregate across depths.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_dim : int
        Number of output features.
    k : int
        Number of graph propagation steps or polynomial terms.
    batch_norm : bool
        Apply batch normalization to aggregated messages. Default is ``False``.
    """

    def __init__(self, input_dim, output_dim, k, batch_norm=False):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.way_multi_field = "sum"
        self.k = k
        self.theta = nn.ModuleList(nn.Linear(input_dim, output_dim) for _ in range(k))
        self.bn1 = nn.BatchNorm1d(output_dim) if batch_norm else None

    def forward(self, features, adjacency):
        """Aggregate projected messages across the configured adjacency powers.

        Parameters
        ----------
        features : torch.Tensor
            Floating node vectors of shape (batch, nodes, features).
        adjacency : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Updated node features of shape (batch, nodes, output_dim).
        """
        power = adjacency
        messages = []
        for depth, projection in enumerate(self.theta):
            if depth:
                power = torch.bmm(power, adjacency)
            messages.append(projection(torch.bmm(power, features)))
        output = torch.cat(messages, -1) if self.way_multi_field == "cat" else sum(messages)
        if self.bn1 is not None:
            output = self.bn1(output.transpose(-1, -2)).transpose(-1, -2)
        return F.leaky_relu(output)

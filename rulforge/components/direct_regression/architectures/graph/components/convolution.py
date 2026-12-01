import torch
from torch import nn
from torch.nn import functional as F


class GCNLayer(nn.Module):
    """Project adjacency-aggregated node features.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    leaky_relu : bool
        Apply the indicated activation to the aggregated node features. Default
        is ``False``.
    """
    def __init__(self, in_features, out_features, leaky_relu=False):
        """See the class documentation for initialization parameters."""
        super(GCNLayer, self).__init__()
        self.leaky_relu = leaky_relu
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, X, A):
        # Add self-loops to the adjacency matrix

        """Project and aggregate node features using the adjacency.

        Parameters
        ----------
        X : torch.Tensor
            Floating node values of shape (batch, nodes, input_features).
        A : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Projected graph features of shape (batch, nodes, out_features).
        """
        A = A + torch.eye(A.size(1)).to(A.device)
        # Normalize the adjacency matrix
        D = torch.diag_embed(torch.sum(A, dim=-1) ** -0.5)
        A_hat = torch.bmm(D, torch.bmm(A, D))
        AX = torch.bmm(A_hat, X)
        out = self.linear(AX)
        return F.leaky_relu(out) if self.leaky_relu else out

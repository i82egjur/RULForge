import torch
from torch import nn


class ChebNet(nn.Module):
    """Apply graph convolution over Chebyshev polynomial basis terms.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of channels produced by the layer.
    K : int
        Number of graph propagation steps or polynomial terms.
    """
    def __init__(self, in_channels, out_channels, K):
        """See the class documentation for initialization parameters."""
        super(ChebNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K

        self.filters = nn.Parameter(torch.Tensor(K, in_channels, out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize the learnable parameters."""
        nn.init.xavier_uniform_(self.filters)

    def forward(self, x, adj_matrix):
        # x: (bs, N, in_channels)
        # adj_matrix: (bs, N, N)

        # Compute Chebyshev polynomials
        """Apply the learned Chebyshev graph convolution to each node.

        Parameters
        ----------
        x : torch.Tensor
            Floating node values of shape (batch, nodes, in_channels).
        adj_matrix : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Updated node features of shape (batch, nodes, out_channels).
        """
        Tx_0 = x  # T0(x)
        Tx_1 = torch.bmm(adj_matrix, x)  # T1(x)

        out = torch.matmul(Tx_0, self.filters[0])
        if self.K > 1:
            out += torch.matmul(Tx_1, self.filters[1])

        for k in range(2, self.K):
            Tx_2 = 2 * torch.bmm(adj_matrix, Tx_1) - Tx_0  # T_k(x) = 2 * A * T_{k-1}(x) - T_{k-2}(x)
            out += torch.matmul(Tx_2, self.filters[k])
            Tx_0, Tx_1 = Tx_1, Tx_2

        return out

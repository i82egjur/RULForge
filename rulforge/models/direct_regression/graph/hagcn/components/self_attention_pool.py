import torch
import torch.nn as nn
import torch.nn.functional as F


class SAGPool(nn.Module):
    """Score and retain a subset of nodes with regularized attention pooling.

    Parameters
    ----------
    input_dimension : int
        Number of input features.
    output_dimension : int
        Number of output features.
    n : int
        Number of items selected for the operation.
    """
    def __init__(self, input_dimension, output_dimension, n):
        """See the class documentation for initialization parameters."""
        super(SAGPool, self).__init__()
        self.rank = nn.Linear(input_dimension, 1)
        self.model = nn.Linear(input_dimension, output_dimension)
        self.n = n

        # Define the MLP for computing prior self-attention scores
        self.mlp = nn.Sequential(
            nn.Linear(input_dimension, input_dimension // 2),
            nn.ReLU(),
            nn.Linear(input_dimension // 2, 1)
        )

    def forward(self, X, A):
        """Select graph nodes and retain the scores used for KL regularization.

        Parameters
        ----------
        X : torch.Tensor
            Floating node features of shape (batch, nodes, features).
        A : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        tuple
            Pooled node features (batch, selected_nodes, output_dimension), pooled
            adjacency (batch, selected_nodes, selected_nodes), and pooling KL
            inputs.
        """
        x_in = X
        A_in = A

        # Compute the output using the adjacency matrix
        x_out = torch.bmm(A_in, x_in)
        x_out = F.leaky_relu(self.model(x_out))

        # Compute prior self-attention scores using the MLP
        P = self.mlp(X)
        P = torch.softmax(P, dim=1)
        P = P.squeeze()

        # Compute scores using self.rank
        x_score = torch.bmm(A, X)
        score = torch.softmax(self.rank(x_score), 1)
        score = score.squeeze()

        # Sort and select top-k nodes based on the score
        _, idx = torch.sort(score, descending=True, dim=1)
        topk = idx[:, :self.n]

        bat_id = torch.arange(X.size(0), device=X.device).unsqueeze(1)
        x_out = x_out[bat_id, topk]
        A_out = A_in[bat_id, topk]
        A_out = torch.transpose(A_out, 1, 2)
        A_out = A_out[bat_id, topk]

        return x_out, A_out, (P.log(), score)

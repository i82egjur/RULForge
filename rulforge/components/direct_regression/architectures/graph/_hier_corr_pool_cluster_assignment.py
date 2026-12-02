import torch
from torch import nn
from torch.nn import functional as F


class Clustering_Assignment_Matrix_cat_proj_prop(nn.Module):
    """Predict soft cluster assignments from node features and their
    connectivity.

    Parameters
    ----------
    in_num_node : int
        Number of graph nodes before pooling.
    input_dimension : int
        Number of input features.
    hidden_dimension : int
        Width of the hidden representation.
    out_num_node : int
        Number of pooled nodes returned.
    """
    def __init__(self, in_num_node, input_dimension,hidden_dimension, out_num_node):
        """Initialize the Clustering Assignment Matrix cat proj prop component.

        Parameters
        ----------
        in_num_node : int
            Number of graph nodes before pooling.
        input_dimension : int
            Number of input features.
        hidden_dimension : int
            Width of the hidden representation.
        out_num_node : int
            Number of pooled nodes returned.
        """
        super(Clustering_Assignment_Matrix_cat_proj_prop, self).__init__()

        self.dimension_mapping = nn.Linear(input_dimension, hidden_dimension)
        self.matrix = nn.Linear(in_num_node+1*hidden_dimension, out_num_node)

    def forward(self, X, in_A):
        ## size of in_A is (bs, N, N)
        ## size of X is (bs, N, d)
        """Infer normalized node-to-cluster assignments.

        Parameters
        ----------
        X : torch.Tensor
            Floating node features of shape (batch, in_num_node, input_dimension).
        in_A : torch.Tensor
            Input adjacency of shape (batch, nodes, nodes).

        Returns
        -------
        torch.Tensor
            Soft assignment matrix of shape (batch, nodes, clusters).
        """
        input_0 = torch.bmm(in_A,X)
        output_0 = torch.sigmoid(self.dimension_mapping(input_0))
        input_ = torch.cat([in_A,output_0],-1)
        out_A = self.matrix(input_)
        out_A = F.softmax(out_A, -2)   ### should use softmax to the first dimension instead of the second dimension
        return out_A

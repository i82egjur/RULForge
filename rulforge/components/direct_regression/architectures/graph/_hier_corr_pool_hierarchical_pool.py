import torch
from torch import nn
from rulforge.components.direct_regression.architectures.graph.components.message_passing import MessagePassing
from rulforge.components.direct_regression.architectures.graph._hier_corr_pool_cluster_assignment import Clustering_Assignment_Matrix_cat_proj_prop


class Graph_Classification_block(nn.Module):
    """Pool a graph with a learned assignment matrix.

    Parameters
    ----------
    input_dimension : int
        Number of input features.
    out_dimension : int
        Number of output features.
    in_nodes : int
        Number of graph nodes before pooling.
    out_nodes : int
        Number of pooled nodes returned.
    """
    def __init__(self, input_dimension, out_dimension, in_nodes, out_nodes):
        """Initialize the Graph Classification block component.

        Parameters
        ----------
        input_dimension : int
            Number of input features.
        out_dimension : int
            Number of output features.
        in_nodes : int
            Number of graph nodes before pooling.
        out_nodes : int
            Number of pooled nodes returned.
        """
        super(Graph_Classification_block, self).__init__()
        self.out_node = out_nodes
        self.Message_Passing = MessagePassing(input_dimension, out_dimension, 1)


        self.Graph_Clustering = Clustering_Assignment_Matrix_cat_proj_prop(in_nodes, input_dimension, out_nodes, out_nodes)

    def forward(self, A, X):
        ## Size of X is (bs, time_length, num_nodes, dimension)
        ## Size of A is (bs, time_length, num_nodes, num_nodes)
        """Return pooled adjacency and updated cluster features.

        Parameters
        ----------
        A : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.
        X : torch.Tensor
            Floating node features of shape (batch, nodes, features).

        Returns
        -------
        tuple of torch.Tensor
            Pooled adjacency (batch, clusters, clusters) and features (batch,
            clusters, out_dimension).
        """
        X_CAM_input = X
        A_input = A

        Clu_Ass_Mat = self.Graph_Clustering(X_CAM_input, A_input) # (bs*time_length, num_nodes, out_nodes)

        X_MPNN_input = torch.bmm(torch.transpose(Clu_Ass_Mat, -1, -2), X_CAM_input)

        A_MPNN_input = torch.bmm(torch.bmm(torch.transpose(Clu_Ass_Mat, -1, -2), A_input), Clu_Ass_Mat)

        X_MPNN_output = self.Message_Passing(X_MPNN_input, A_MPNN_input)

        return A_MPNN_input, X_MPNN_output

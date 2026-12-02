import torch
from rulforge.core.distances import squared_difference
from torch.nn import functional as F



def pairwise_cosine(features, min_norm_product=None, *, explicit_norm=False):
    """Return pairwise cosine with the graph's requested norm and denominator floor."""
    transpose = features.transpose(-1, -2)
    norms = (squared_difference(features).sum(dim=-1, keepdim=True).sqrt()
             if explicit_norm else torch.norm(features, dim=-1, keepdim=True))
    denominator = torch.matmul(norms, norms.transpose(-1, -2))
    if min_norm_product is not None:
        denominator = denominator.clamp(min=min_norm_product)
    return torch.matmul(features, transpose) / denominator


class GraphConstruction:
    @staticmethod
    def pcc_graph_construction(data, min_norm_product=None):
        """Compute the pairwise Pearson correlations of node feature vectors.

        Parameters
        ----------
        data : torch.Tensor
            Floating node feature vectors of shape (batch, nodes, features).
        min_norm_product : float or None
            Positive pairwise norm-product floor for correlation denominators, if
            specified. Default is ``None``.

        Returns
        -------
        torch.Tensor
            Batched Pearson adjacency of shape (batch, nodes, nodes).
        """
        centered = data - data.mean(dim=-1, keepdim=True)
        return pairwise_cosine(centered, min_norm_product)

    @staticmethod
    def dot_graph_construction(node_features):
        ## node features size is (bs, N, dimension)
        ## output size is (bs, N, N)
        """Construct batched adjacency weights from node dot products.

        Parameters
        ----------
        node_features : torch.Tensor
            Floating node feature vectors with shape (batch, nodes, features).

        Returns
        -------
        torch.Tensor
            Batched adjacency of shape (batch, nodes, nodes).
        """
        _, N, _ = node_features.size()

        node_features_1 = torch.transpose(node_features, 1, 2)
        Adj = torch.bmm(node_features, node_features_1)
        eyes_like = torch.eye(N, device=Adj.device, dtype=Adj.dtype).unsqueeze(0)
        eyes_like_inf = eyes_like*1e8
        Adj = F.leaky_relu(Adj-eyes_like_inf)
        Adj = F.softmax(Adj, dim = -1)
        Adj = Adj+eyes_like


        return Adj


pcc_graph_construction = GraphConstruction.pcc_graph_construction
dot_graph_construction = GraphConstruction.dot_graph_construction

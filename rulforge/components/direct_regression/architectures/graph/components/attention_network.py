import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.direct_regression.architectures.graph.components.attention_layer import GraphAttentionLayer


class GAT(nn.Module):
    """Average independently parameterized graph attention heads.

    Parameters
    ----------
    nfeat : int
        Number of input features.
    nout : int
        Number of output features.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    nheads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    factorized : bool
        Compute additive attention terms without explicitly concatenating node
        pairs. Default is ``False``.
    relu : bool
        Apply the indicated activation to the aggregated node features. Default
        is ``False``.
    """
    def __init__(self, nfeat, nout, dropout, nheads, factorized=False, relu=False):
        """See the class documentation for initialization parameters."""
        super(GAT, self).__init__()
        self.dropout = dropout
        self.relu = relu
        self.attentions = [GraphAttentionLayer(nfeat, nout, dropout=dropout, factorized=factorized) for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

    def forward(self, x, adj):
        """Average head outputs and apply ReLU if configured.

        Parameters
        ----------
        x : torch.Tensor
            Floating node values of shape (batch, nodes, input_features).
        adj : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Mean over graph attention heads, with shape (batch, nodes, nout).
        """
        x = torch.stack([att(x, adj) for att in self.attentions], dim=0)
        x = x.mean(0)
        return F.relu(x) if self.relu else x

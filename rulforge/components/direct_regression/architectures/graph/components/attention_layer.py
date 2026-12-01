import torch
from torch import nn
from torch.nn import functional as F


class GraphAttentionLayer(nn.Module):
    """Aggregate adjacent node features with learned attention.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    alpha : float
        Negative slope of the Leaky ReLU used for graph attention logits.
        Default is ``0.1``.
    factorized : bool
        Compute additive attention terms without explicitly concatenating node
        pairs. Default is ``False``.
    """
    def __init__(self, in_features, out_features, dropout, alpha=0.1, factorized=False):
        """See the class documentation for initialization parameters."""
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.factorized = factorized
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha

        self.linear = nn.Linear(in_features, out_features)
        self.attention = nn.Linear(2 * out_features, 1)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        """Weight softmax attention by adjacency and aggregate the projected
        neighbors.

        Parameters
        ----------
        h : torch.Tensor
            Floating node vectors of shape (batch, nodes, features).
        adj : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Attention-aggregated node features of shape (batch, nodes,
            out_features).
        """
        Wh = self.linear(h)  # bs, N, out_features
        e = self._prepare_attentional_mechanism_input(Wh)

        attention = F.softmax(e, dim=2)
        attention = F.dropout(attention, self.dropout, training=self.training)

        # Multiply attention coefficients by the adjacency matrix

        attention = attention * adj

        h_prime = torch.matmul(attention, Wh)

        return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        if self.factorized:
            left, right = self.attention.weight.split(self.out_features, dim=1)
            source = F.linear(Wh, left, self.attention.bias)
            target = F.linear(Wh, right).transpose(1, 2)
            return self.leakyrelu(source + target)
        bs, N, out_features = Wh.size()
        Wh1 = Wh.unsqueeze(2).repeat(1, 1, N, 1).view(bs, N * N, out_features)
        Wh2 = Wh.unsqueeze(1).repeat(1, N, 1, 1).view(bs, N * N, out_features)
        e = torch.cat([Wh1, Wh2], dim=2)
        e = self.leakyrelu(self.attention(e)).view(bs, N, N)

        return e

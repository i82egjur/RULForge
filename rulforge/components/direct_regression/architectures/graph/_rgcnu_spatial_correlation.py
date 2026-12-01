import torch.nn as nn
import torch.nn.functional as F
from rulforge.components.direct_regression.architectures.graph.components.convolution import GCNLayer


class SCL(nn.Module):
    """Apply graph propagation to the spatial correlation representation.

    Parameters
    ----------
    hidden_dim : int
        Width of the hidden representation.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    """
    def __init__(self, hidden_dim, dropout=0.5):
        """See the class documentation for initialization parameters."""
        super(SCL, self).__init__()
        self.gcn1 = GCNLayer(1, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.conv1d = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, X, A):
        """Propagate observations through the spatial correlation layers.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).
        A : torch.Tensor
            Graph weights of shape (batch * time, nodes, nodes).

        Returns
        -------
        torch.Tensor
            Spatial features of shape (batch, nodes, time), aligned with X.
        """
        bs, N, L = X.size()
        X = X.permute(0, 2, 1).reshape(bs * L, N, 1)  # (bs*L, N, 1)
        X = F.relu(self.gcn1(X, A))
        X = F.relu(self.gcn2(X, A))
        X = self.dropout(X)

        X = self.conv1d(X.permute(0, 2, 1)).permute(0, 2, 1)  # (bs*L, N, 1)
        X = X.reshape(bs, L, N).permute(0, 2, 1)  # (bs, N, L)
        return X

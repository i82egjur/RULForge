import torch
import torch.nn as nn
import torch.nn.functional as F


class adj_construction(nn.Module):
    """Build trainable adjacency from projected sensor time series.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    alpha : float
        Scalar coefficient used by the component.
    """
    def __init__(self, num_nodes, time_length, alpha):
        """Initialize the adj construction component.

        Parameters
        ----------
        num_nodes : int
            Number of sensor nodes in each input graph.
        time_length : int
            Number of time steps expected per sequence.
        alpha : float
            Scalar coefficient used by the component.
        """
        super(adj_construction, self).__init__()
        self.alpha = alpha
        self.trainable_theta1 = nn.Linear(time_length, num_nodes)
        self.trainable_theta2 = nn.Linear(time_length, num_nodes)
    def forward(self, X):
        """Construct adjacency from trainable projections of each sensor history.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).

        Returns
        -------
        torch.Tensor
            Sensor adjacency of shape (batch, nodes, nodes).
        """
        alpha = self.alpha
        A1 = torch.tanh(alpha * self.trainable_theta1(X))
        A2 = torch.tanh(alpha * self.trainable_theta2(X))
        A = F.relu(torch.tanh(alpha * (torch.bmm(A1, A2.permute(0, 2, 1)) - torch.bmm(A2, A1.permute(0, 2, 1)))))

        return A

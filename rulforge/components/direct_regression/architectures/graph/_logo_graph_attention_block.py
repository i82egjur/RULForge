import torch
import torch.nn as nn


class Graph_atten_block(nn.Module):
    """Fuse local and global graph correlations using attention.

    Parameters
    ----------
    num_node : int
        Number of sensor nodes in each input graph.
    out_dimension : int
        Number of output features.
    """
    def __init__(self, num_node, out_dimension):
        """Initialize the Graph atten block component.

        Parameters
        ----------
        num_node : int
            Number of sensor nodes in each input graph.
        out_dimension : int
            Number of output features.
        """
        super(Graph_atten_block, self).__init__()

        self.W_Z_T = nn.Linear(num_node, out_dimension)
        self.W_Z_G = nn.Linear(num_node, out_dimension)
        self.W_R_T = nn.Linear(num_node, num_node)
        self.W_R_G = nn.Linear(num_node, num_node)
        self.W_h_T = nn.Linear(num_node, num_node)
        self.W_h = nn.Linear(num_node, num_node)

    def forward(self, A_T, A_G):

        """Fuse local and global adjacency with learned attention.

        Parameters
        ----------
        A_T : torch.Tensor
            Local or global sensor adjacency, with shape (batch, nodes, nodes).
        A_G : torch.Tensor
            Local or global sensor adjacency, with shape (batch, nodes, nodes).

        Returns
        -------
        torch.Tensor
            Fused graph of shape (batch, nodes, nodes).
        """
        _, _, N = A_T.size()

        z = torch.sigmoid(self.W_Z_T(A_T)+ self.W_Z_G(A_G))

        r = torch.sigmoid(self.W_R_T(A_T)+ self.W_R_G(A_G))

        A_hat = torch.tanh(self.W_h_T(A_G) + self.W_h(r))

        A_final = (1-z)*A_T + z*A_hat

        eyes_like = torch.eye(N, device=A_final.device, dtype=A_final.dtype).unsqueeze(0)

        eyes_like_inf = eyes_like * 1e8

        A_final = A_final - eyes_like_inf

        A_final = torch.softmax(A_final, dim = -1)

        A_final = A_final+eyes_like

        return A_final

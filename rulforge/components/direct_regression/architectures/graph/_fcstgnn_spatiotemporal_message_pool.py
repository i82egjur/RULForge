import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.direct_regression.architectures.graph.components.message_passing import MessagePassing
from rulforge.components.direct_regression.architectures.graph._fcstgnn_window_adjacency import Dot_Graph_Construction_weights


class GraphConvpoolMPNN_block_v6(nn.Module):
    """Aggregate and pool fully connected spatio-temporal neighborhoods.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_dim : int
        Number of output features.
    num_sensors : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    time_window_size : int
        Positive number of consecutive patches in each graph neighborhood.
    stride : int or sequence of int
        Step between successive windows or kernel positions.
    decay : float
        Multiplicative edge weight decay per patch of temporal separation.
    pool_choice : {'mean', 'max'}
        Reduction over the graph neighborhood's patch axis.
    """
    def __init__(self, input_dim, output_dim, num_sensors, time_length, time_window_size, stride, decay, pool_choice):
        """Initialize the GraphConvpoolMPNN block v6 component.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        output_dim : int
            Number of output features.
        num_sensors : int
            Number of sensor nodes in each input graph.
        time_length : int
            Number of time steps expected per sequence.
        time_window_size : int
            Positive number of consecutive patches in each graph neighborhood.
        stride : int or sequence of int
            Step between successive windows or kernel positions.
        decay : float
            Multiplicative edge weight decay per patch of temporal separation.
        pool_choice : {'mean', 'max'}
            Reduction over the graph neighborhood's patch axis.
        """
        super(GraphConvpoolMPNN_block_v6, self).__init__()
        self.time_window_size = time_window_size
        self.stride = stride
        self.output_dim = output_dim

        self.graph_construction = Dot_Graph_Construction_weights(input_dim)
        self.BN = nn.BatchNorm1d(input_dim)

        self.MPNN = MessagePassing(input_dim, output_dim, k=1, batch_norm=True)

        self.pre_relation = GraphConvpoolMPNN_block_v6.Mask_Matrix(num_sensors,time_window_size,decay)

        self.pool_choice = pool_choice
    def forward(self, input):
        ## input size (bs, time_length, num_nodes, input_dim)
        ## output size (bs, output_node_t, output_node_s, output_dim)

        """Propagate messages across temporal neighborhoods and pool their features.

        Parameters
        ----------
        input : torch.Tensor
            Node features of shape (batch, patches, sensors, features).

        Returns
        -------
        torch.Tensor
            Pooled embeddings of shape (batch, windows, sensors, output_dim).
        """
        input_con = GraphConvpoolMPNN_block_v6.Conv_GraphST(input, self.time_window_size, self.stride)
        ## input_con size (bs, num_windows, num_sensors, time_window_size, feature_dim)
        bs, num_windows, num_sensors, time_window_size, feature_dim = input_con.size()
        input_con_ = torch.transpose(input_con, 2,3)
        input_con_ = torch.reshape(input_con_, [bs*num_windows, time_window_size*num_sensors, feature_dim])

        A_input = self.graph_construction(input_con_)

        A_input = A_input * self.pre_relation.to(A_input.device)


        input_con_ = torch.transpose(input_con_, -1, -2)
        input_con_ = self.BN(input_con_)
        input_con_ = torch.transpose(input_con_, -1, -2)
        X_output = self.MPNN(input_con_, A_input)


        X_output = torch.reshape(X_output, [bs, num_windows, time_window_size,num_sensors, self.output_dim])

        if self.pool_choice == 'mean':
            X_output = torch.mean(X_output, 2)
        elif self.pool_choice == 'max':

            X_output, _ = torch.max(X_output, 2)
        else:
            raise ValueError("Graph pooling must be mean or max")

        return X_output

    @staticmethod
    def Conv_GraphST(input, time_window_size, stride):
        ## input size is (bs, time_length, num_sensors, feature_dim)
        ## output size is (bs, num_windows, num_sensors, time_window_size, feature_dim)
        """Unfold the input into overlapping temporal graph neighborhoods.

        Parameters
        ----------
        input : torch.Tensor
            Node features of shape (batch, patches, sensors, features).
        time_window_size : int
            Positive number of consecutive patches in each graph neighborhood.
        stride : int or sequence of int
            Step between successive windows or kernel positions.

        Returns
        -------
        torch.Tensor
            Unfolded windows of shape (batch, windows, sensors, time_window_size,
            features).
        """
        bs, _, num_sensors, feature_dim = input.size()
        x_ = torch.transpose(input, 1, 3)

        y_ = F.unfold(x_, (num_sensors, time_window_size), stride=stride)

        y_ = torch.reshape(y_, [bs, feature_dim, num_sensors, time_window_size, -1])
        y_ = torch.transpose(y_, 1,-1)

        return y_

    @staticmethod
    def Mask_Matrix(num_node, time_length, decay_rate):
        """Build a temporal decay matrix for edges between patches.

        Parameters
        ----------
        num_node : int
            Number of sensor nodes in each input graph.
        time_length : int
            Number of time steps expected per sequence.
        decay_rate : float
            Multiplicative edge weight decay per patch of temporal separation.

        Returns
        -------
        torch.Tensor
            Float temporal weight matrix with num_node * time_length rows and
            columns.
        """
        Adj = torch.ones(num_node * time_length, num_node * time_length)
        for i in range(time_length):
            v = 0
            for r_i in range(i,time_length):
                idx_s_row = i * num_node
                idx_e_row = (i + 1) * num_node
                idx_s_col = (r_i) * num_node
                idx_e_col = (r_i + 1) * num_node
                Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] = Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] * (decay_rate ** (v))
                v = v+1
            v=0
            for r_i in range(i+1):
                idx_s_row = i * num_node
                idx_e_row = (i + 1) * num_node
                idx_s_col = (i-r_i) * num_node
                idx_e_col = (i-r_i + 1) * num_node
                Adj[idx_s_row:idx_e_row,idx_s_col:idx_e_col] = Adj[idx_s_row:idx_e_row,idx_s_col:idx_e_col] * (decay_rate ** (v))
                v = v+1

        return Adj


Conv_GraphST = GraphConvpoolMPNN_block_v6.Conv_GraphST
Mask_Matrix = GraphConvpoolMPNN_block_v6.Mask_Matrix

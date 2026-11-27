"""Fully connected spatial-temporal graph network for RUL.

Notes
-----
**FC_STGNN**

The FC_STGNN preset uses the supervised training plan. Keeps fully connected
graph construction and graph convolution. RULForge supplies the benchmark
geometry, fitting and sensor representation. The graph backbone consumes
(batch, nodes, time) floating tensors. Preset loaders transpose time-major
sensor windows. The bearing adapter extracts patch features and uses feature
channels as graph nodes. Train the patch CNN, distance-decayed message passing
and pooled point head jointly by MSE.

The default components are model=FC_STGNN, regressor=dense_column. The
configured loss slots are supervised=mse, validation=mse. Prediction returns a
deterministic point vector (observations,) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Wang et al. (2024), Fully-Connected Spatial-Temporal Graph for Multivariate
Time-Series Data. https://arxiv.org/abs/2309.05305

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("FC_STGNN", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from rulforge.architectures.components.graph import MessagePassing, dot_graph_construction
from rulforge.architectures.registry import build_regressor


class Feature_extractor_1DCNN_RUL(nn.Module):
    """Encode time patches for connected spatial-temporal graph propagation.

    Parameters
    ----------
    input_channels : int
        Number of input channels.
    num_hidden : int
        Width of the hidden representation.
    out_dim : int
        Number of output features.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``8``.
    stride : int or sequence of int
        Step between successive windows or kernel positions. Default is ``1``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0``.
    """
    def __init__(self, input_channels, num_hidden, out_dim, kernel_size = 8, stride = 1, dropout = 0):
        """Initialize the Feature extractor 1DCNN RUL component.

        Parameters
        ----------
        input_channels : int
            Number of input channels.
        num_hidden : int
            Width of the hidden representation.
        out_dim : int
            Number of output features.
        kernel_size : int
            Width of the temporal kernel in samples at the layer input. Default is
            ``8``.
        stride : int or sequence of int
            Step between successive windows or kernel positions. Default is ``1``.
        dropout : float
            Drop probability in [0, 1] for the corresponding layer during training.
            Default is ``0``.
        """
        super(Feature_extractor_1DCNN_RUL, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(num_hidden, out_dim, kernel_size=kernel_size, stride=1, bias=False, padding=1),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )


    def forward(self, x_in):
        ### input dim is (bs, tlen, feature_dim)
        """Encode each time patch with the convolutional feature extractor.

        Parameters
        ----------
        x_in : torch.Tensor
            Floating input patches of shape (patches, time, channels).

        Returns
        -------
        torch.Tensor
            Encoded patches in channel-first order (patches, out_dim,
            encoded_time).
        """
        x = torch.transpose(x_in, -1,-2)

        x = self.conv_block1(x)
        x = self.conv_block2(x)

        return x


class Dot_Graph_Construction_weights(nn.Module):
    """Learn a projection for dot-product adjacency.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    """
    def __init__(self, input_dim):
        """Initialize the Dot Graph Construction weights component.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        """
        super().__init__()
        self.mapping = nn.Linear(input_dim, input_dim)

    def forward(self, node_features):
        """Construct graph weights from the projected node features.

        Parameters
        ----------
        node_features : torch.Tensor
            Floating node feature vectors with shape (batch, nodes, features).

        Returns
        -------
        torch.Tensor
            Dot-product adjacency of shape (batch, nodes, nodes).
        """
        return dot_graph_construction(self.mapping(node_features))


class PositionalEncoding(nn.Module):
    """Add sinusoidal positions along the patch sequence.

    Parameters
    ----------
    d_model : int
        Width of the embedding.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    max_len : int
        Maximum supported number of positions in the encoding table. Default is
        ``5000``.
    """

    def __init__(self, d_model, dropout, max_len=5000):
        """See the class documentation for initialization parameters."""
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             -(math.log(100.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):

        """Add fixed sinusoidal positions to the input and apply dropout.

        Parameters
        ----------
        x : torch.Tensor
            Floating embeddings of shape (batch, positions, d_model).

        Returns
        -------
        torch.Tensor
            Tensor with the shape of x after positions and dropout.
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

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

        self.pre_relation = Mask_Matrix(num_sensors,time_window_size,decay)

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
        input_con = Conv_GraphST(input, self.time_window_size, self.stride)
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


class FCSTGNN(nn.Module):
    """Fully connected spatial-temporal graph neural network for sensor-window
    RUL prediction.

    Parameters
    ----------
    patch_size : int
        Number of input time steps in a patch.
    num_patch : int
        Number of temporal patches or windows expected by the model.
    encoder_time_out : int
        Number of time positions output by the patch CNN.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    encoder_out_dim : int
        Width of the hidden representation.
    encoder_conv_kernel : int
        Width of the temporal kernel in samples at the layer input.
    hidden_dim : int
        Width of the hidden representation.
    num_sequential : int
        Graph message-passing depth.
    num_node : int
        Number of sensor nodes in each input graph.
    num_windows : int
        Number of temporal patches or windows expected by the model.
    pooling_choice : {'mean', 'max'}
        Reduction over the graph neighborhood's patch axis. Default is
        ``'mean'``.
    decay : float
        Multiplicative edge weight decay per patch of temporal separation.
        Default is ``0.7``.
    moving_window : sequence of int
        Temporal neighborhood sizes for the parallel graph-pooling blocks.
        Default is ``(2, 2)``.
    stride : int or sequence of int
        Step between successive windows or kernel positions. Default is ``(1,
        2)``.
    positional_dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    max_positions : int
        Maximum supported number of positions in the encoding table. Default is
        ``5000``.
    encoder_dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.0``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, patch_size, num_patch, encoder_time_out,
                 encoder_hidden_dim, encoder_out_dim, encoder_conv_kernel,
                 hidden_dim, num_sequential, num_node, num_windows, pooling_choice="mean",
                 decay=0.7, moving_window=(2, 2), stride=(1, 2),
                 positional_dropout=0.1, max_positions=5000, encoder_dropout=0., regressor=None):
        """See the class documentation for initialization parameters."""
        super(FCSTGNN, self).__init__()
        self.patch_size = patch_size
        self.num_patch = num_patch

        self.nonlin_map = Feature_extractor_1DCNN_RUL(1, encoder_hidden_dim, encoder_out_dim,kernel_size=encoder_conv_kernel, dropout=encoder_dropout)
        self.nonlin_map2 = nn.Sequential(
            nn.Linear(encoder_out_dim*encoder_time_out, 2*hidden_dim),
            nn.BatchNorm1d(2*hidden_dim)
        )

        self.positional_encoding = PositionalEncoding(2*hidden_dim, positional_dropout, max_len=max_positions)

        self.MPNN1 = GraphConvpoolMPNN_block_v6(2*hidden_dim, hidden_dim, num_node, num_sequential, time_window_size=moving_window[0], stride=stride[0], decay = decay, pool_choice=pooling_choice)
        self.MPNN2 = GraphConvpoolMPNN_block_v6(2*hidden_dim, hidden_dim, num_node, num_sequential, time_window_size=moving_window[1], stride=stride[1], decay = decay, pool_choice=pooling_choice)


        self.output_size = hidden_dim * num_windows * num_node
        self.fc = build_regressor(
            regressor or "dense_column", input_dim=self.output_size,
            input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(2*hidden_dim, 2*hidden_dim, hidden_dim), named=True)))


    def forward(self, X):
        """Predict RUL from the sensor graph.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch, 1) with the default head.
        """
        return self.predict_with_representation(X)[0]

    def predict_with_representation(self, X):
        ## Input X size is (bs, channel, time_length)
        """Predict RUL and return the features supplied to the readout.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.

        Returns
        -------
        tuple of torch.Tensor
            Point RUL of shape (batch, 1) and latent vectors of shape (batch,
            features) with the default head.
        """
        bs, num_node, _ = X.size()
        X = torch.reshape(X, [bs, num_node, self.num_patch, self.patch_size])
        X = torch.transpose(X, 1, 2)

        bs, tlen, num_node, dimension = X.size() ### tlen = 1


        ### Graph Generation
        A_input = torch.reshape(X, [bs*tlen*num_node, dimension, 1])
        A_input_ = self.nonlin_map(A_input)
        A_input_ = torch.reshape(A_input_, [bs*tlen*num_node,-1])
        A_input_ = self.nonlin_map2(A_input_)
        A_input_ = torch.reshape(A_input_, [bs, tlen,num_node,-1])

        ## positional encoding before mapping starting
        X_ = torch.reshape(A_input_, [bs,tlen,num_node, -1])
        X_ = torch.transpose(X_,1,2)
        X_ = torch.reshape(X_,[bs*num_node, tlen, -1])
        X_ = self.positional_encoding(X_)
        X_ = torch.reshape(X_,[bs,num_node, tlen, -1])
        X_ = torch.transpose(X_,1,2)
        A_input_ = X_

        ## positional encoding before mapping ending


        MPNN_output1 = self.MPNN1(A_input_)
        MPNN_output2 = self.MPNN2(A_input_)


        features1 = torch.reshape(MPNN_output1, [bs, -1])
        features2 = torch.reshape(MPNN_output2, [bs, -1])

        features = torch.cat([features1,features2],-1)

        return self.fc(features), features

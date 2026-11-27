"""Hierarchical correlation pooling for RUL.

Notes
-----
**HierCorrPool**

The HierCorrPool preset uses the supervised training plan. Grouped temporal CNN
and correlation pooling. Bearing features use the shared extractor in place of
the historical STFT front end. The graph backbone consumes (batch, nodes, time)
floating tensors. Preset loaders transpose time-major sensor windows. The
bearing adapter extracts patch features and uses feature channels as graph
nodes. Jointly train the grouped temporal convolutions, hierarchical pooling
and point head using MSE.

The default components are model=HierCorrPool, regressor=linear. The configured
loss slots are supervised=mse, validation=mse. Prediction returns a
deterministic point vector (observations,) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Wang et al., Multivariate Time Series Representation Learning via Hierarchical
Correlation Pooling Boosted Graph Neural Network.
https://personal.ntu.edu.sg/xlli/publication/TAI.pdf

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("HierCorrPool", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
import torch
from torch import nn
from torch.nn import functional as F

from rulforge.architectures.components.graph import MessagePassing, dot_graph_construction
from rulforge.architectures.registry import build_regressor


class Feature_extractor_1DCNN(nn.Module):
    """Encode sensor patches with the pooling model's convolutional stack.

    Parameters
    ----------
    input_channels : int
        Number of input channels.
    num_hidden : int
        Width of the hidden representation.
    output_dimension : int
        Number of output features.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    stride : int or sequence of int
        Step between successive windows or kernel positions.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    """
    def __init__(self, input_channels, num_hidden, output_dimension, kernel_size, stride, dropout):
        """Initialize the Feature extractor 1DCNN component.

        Parameters
        ----------
        input_channels : int
            Number of input channels.
        num_hidden : int
            Width of the hidden representation.
        output_dimension : int
            Number of output features.
        kernel_size : int
            Width of the temporal kernel in samples at the layer input.
        stride : int or sequence of int
            Step between successive windows or kernel positions.
        dropout : float
            Drop probability in [0, 1] for the corresponding layer during training.
        """
        super(Feature_extractor_1DCNN, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(num_hidden, num_hidden*2, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(num_hidden*2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(num_hidden*2, num_hidden*4, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(num_hidden*4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )


    def forward(self, x_in):
        """Encode channels with grouped temporal convolutions.

        Parameters
        ----------
        x_in : torch.Tensor
            Channel-first input of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Encoded sequence in channel-first layout.
        """
        x = self.conv_block1(x_in)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return x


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


class HierCorrPool(nn.Module):
    """Hierarchical correlation pooling for sensor-window RUL prediction.

    Parameters
    ----------
    patch_size : int
        Number of input time steps in a patch.
    num_patch : int
        Number of temporal patches or windows expected by the model.
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    embedding_dim : int
        Width of the embedding.
    num_nodes : int
        Number of sensor nodes in each input graph.
    encoder_conv_kernel : int
        Width of the temporal kernel in samples at the layer input.
    num_nodes_out : int
        Number of pooled nodes returned.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    cnn_kernel : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``8``.
    cnn_dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.35``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, patch_size, num_patch, input_dim, hidden_dim, embedding_dim, num_nodes, encoder_conv_kernel, num_nodes_out, feature_extractor=None, cnn_kernel=8, cnn_dropout=0.35, regressor=None):
        """See the class documentation for initialization parameters."""
        super(HierCorrPool, self).__init__()
        self.feature_extractor = feature_extractor
        num_nodes_in = num_nodes

        self.patch_size = patch_size
        self.num_patch = num_patch
        self.encoder_conv_kernel = encoder_conv_kernel
        self.Time_Preprocessing = Feature_extractor_1DCNN(patch_size * num_nodes_in,
                                                                     hidden_dim * num_nodes_in,
                                                                     embedding_dim * num_nodes_in, cnn_kernel, 1, cnn_dropout)

        self.gc1 = Graph_Classification_block(embedding_dim * self.encoder_conv_kernel, embedding_dim * self.encoder_conv_kernel * 3,
                                   num_nodes_in, num_nodes_out)

        self.fc_0 = nn.Linear(self.encoder_conv_kernel * num_nodes_out * embedding_dim * 3, embedding_dim * 3)
        self.output_size = embedding_dim * 3
        self.fc_1 = build_regressor(regressor or "linear", input_dim=self.output_size,
                                     input_kind="vector", prediction_kind="point_column")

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
        if self.feature_extractor is not None:
            X = self.feature_extractor(X.transpose(1, 2)).transpose(1, 2)
        bs, num_node, _ = X.size()
        X = torch.reshape(X, [bs, num_node, self.num_patch, self.patch_size])
        X = torch.transpose(X, 1, 2)

        bs, tlen, num_node, dimension = X.size()

        X = torch.reshape(X, [bs, tlen, dimension * num_node])
        TD_input = torch.transpose(X, 2, 1)  ### size is (bs, dimension*num_node, tlen)
        TD_output = self.Time_Preprocessing(TD_input)  ### size is (bs, out_dimension*num_node, tlen)
        TD_output = torch.transpose(TD_output, 2, 1)  ### size is (bs, tlen, out_dimension*num_node

        GC_input = torch.reshape(TD_output, [bs, self.encoder_conv_kernel, num_node, -1])
        GC_input = torch.transpose(GC_input, 1, 2)

        GC_input = torch.reshape(GC_input, [bs, num_node, -1])  ## size is (bs*tlen, num_node, embedding_size)

        A_output = dot_graph_construction(GC_input)  ## size is (bs*tlen, num_node, num_node)

        A_output, GC_output = self.gc1(A_output, GC_input)


        GC_output = torch.reshape(GC_output, [bs, -1])

        latent = F.leaky_relu(self.fc_0(GC_output))
        return F.leaky_relu(self.fc_1(latent)), latent

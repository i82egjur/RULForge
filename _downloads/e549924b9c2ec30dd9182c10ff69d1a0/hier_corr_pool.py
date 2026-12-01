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
:func:`rulforge.method_catalog`.

References
----------
Wang et al., Multivariate Time Series Representation Learning via Hierarchical
Correlation Pooling Boosted Graph Neural Network.
https://personal.ntu.edu.sg/xlli/publication/TAI.pdf

"""

import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.direct_regression.architectures.graph.components.construction import dot_graph_construction
from rulforge.components._registry import build_regressor
from rulforge.components.direct_regression.architectures.graph._hier_corr_pool_temporal_node_features import Feature_extractor_1DCNN
from rulforge.components.direct_regression.architectures.graph._hier_corr_pool_hierarchical_pool import Graph_Classification_block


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

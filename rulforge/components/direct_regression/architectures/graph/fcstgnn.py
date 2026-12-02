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
:func:`rulforge.method_catalog`.

References
----------
Wang et al. (2024), Fully-Connected Spatial-Temporal Graph for Multivariate
Time-Series Data. https://arxiv.org/abs/2309.05305

"""

import torch
from torch import nn
from rulforge.components._registry import build_regressor
from rulforge.components.direct_regression.architectures.graph._fcstgnn_conv_node_features import Feature_extractor_1DCNN_RUL
from rulforge.components.direct_regression.architectures.graph._fcstgnn_positional_encoding import PositionalEncoding
from rulforge.components.direct_regression.architectures.graph._fcstgnn_spatiotemporal_message_pool import (
    GraphConvpoolMPNN_block_v6,
)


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

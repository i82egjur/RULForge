"""Spatio-temporal graph convolution for supervised RUL prediction.

Notes
-----
**ST_Conv**

The ST_Conv preset uses the supervised training plan. Pearson graph
construction and temporal convolution. The graph backbone consumes (batch,
nodes, time) floating tensors. Preset loaders transpose time-major sensor
windows. The bearing adapter extracts patch features and uses feature channels
as graph nodes. Train the spatial graph and temporal convolution branches
jointly with a point MSE objective.

The default components are model=ST_Conv, regressor=linear. The configured loss
slots are supervised=mse, validation=mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Wang et al. (2021), Spatio-temporal graph convolutional neural network for
remaining useful life estimation of aircraft engines.
https://doi.org/10.1007/s42401-020-00070-x

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("ST_Conv", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.registry import build_regressor

from rulforge.architectures.components.graph import MessagePassing, TemporalConvNet, pcc_graph_construction

import torch
import torch.nn as nn
import torch.nn.functional as F
# import torch_geometric.nn as pyg_nn
# from torch_geometric.utils import from_scipy_sparse_matrix


class CNNLayer(nn.Module):
    """Convolve and activate a channel-first time sequence.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of channels produced by the layer.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    stride : int or sequence of int
        Step between successive windows or kernel positions. Default is ``1``.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        """See the class documentation for initialization parameters."""
        super(CNNLayer, self).__init__()
        # padding = ((stride - 1) * 1 + kernel_size - stride) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0, stride=stride)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        # x = torch.transpose(x, -1,-2)
        """Apply temporal convolution, normalization and activation.

        Parameters
        ----------
        x : torch.Tensor
            Floating temporal features of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Activated tensor of shape (batch, out_channels, output_time).
        """
        padding = self.conv.kernel_size[0] - 1
        x = self.conv(F.pad(x, (padding // 2, padding - padding // 2)))
        x = self.bn(x)
        # x = torch.transpose(x, -1,-2)

        return F.relu(x)


# class TCNLayer(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, dilation = 2, stride=1):
#         super(TCNLayer, self).__init__()
#         self.tcn = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
#                               padding=0, stride=stride, dilation=dilation)
#         self.bn = nn.BatchNorm1d(out_channels)
#
#     def forward(self, x):
#         # x = torch.transpose(x, -1,-2)
#
#         x = self.tcn(x)
#         x = self.bn(x)
#         # x = torch.transpose(x, -1,-2)
#
#         return F.relu(x)

class STConv(nn.Module):
    """Spatio-temporal graph convolution for sensor-window RUL prediction.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, num_nodes, time_length, kernel_size, regressor=None):
        """See the class documentation for initialization parameters."""
        super(STConv, self).__init__()
        self.gcn_layer_1 = MessagePassing(time_length, time_length, k=1)
        self.cnn_layer_1 = CNNLayer(num_nodes, num_nodes, kernel_size)
        self.tcn_layer_1 = TemporalConvNet(num_nodes, [num_nodes,num_nodes], kernel_size)

        self.gcn_layer_2 = MessagePassing(time_length, time_length, k=1)
        self.cnn_layer_2 = CNNLayer(num_nodes, num_nodes, kernel_size)
        self.tcn_layer_2 = TemporalConvNet(num_nodes, [num_nodes,num_nodes], kernel_size)


        self.theta1 = nn.Parameter(torch.randn(1))
        self.theta2 = nn.Parameter(torch.randn(1))
        self.theta3 = nn.Parameter(torch.randn(1))
        self.theta4 = nn.Parameter(torch.randn(1))


        self.output_size = num_nodes*time_length
        self.fc = build_regressor(regressor or "linear", input_dim=self.output_size,
                                     input_kind="vector", prediction_kind="point_column")


    def forward(self, x):
        """Predict RUL from the sensor graph.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch, 1) with the default head.
        """
        return self.predict_with_representation(x)[0]

    def predict_with_representation(self, x):
        """Predict RUL and return the features supplied to the readout.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.

        Returns
        -------
        tuple of torch.Tensor
            Point RUL of shape (batch, 1) and latent vectors of shape (batch,
            features) with the default head.
        """
        bs, _, _ = x.size()

        # GCN branch
        adj = pcc_graph_construction(x)
        gcn_output_1 = self.gcn_layer_1(x, adj)
        gcn_output_1 = self.cnn_layer_1(gcn_output_1)
        # TCN branch
        tcn_output_1 = self.tcn_layer_1(x)

        # GCN branch
        adj = pcc_graph_construction(x)
        gcn_output_2 = self.gcn_layer_1(x, adj)
        gcn_output_2 = self.cnn_layer_1(gcn_output_2)
        # TCN branch
        tcn_output_2 = self.tcn_layer_1(x)


        # Combine TCN and GCN outputs
        combined_output = torch.tanh(self.theta1 * tcn_output_1 + self.theta2 * gcn_output_1) * torch.sigmoid(self.theta3 * tcn_output_2 + self.theta4 * gcn_output_2)
        residual_output = combined_output+x

        ## Output

        residual_output = residual_output.view(bs,-1)

        return self.fc(residual_output), residual_output

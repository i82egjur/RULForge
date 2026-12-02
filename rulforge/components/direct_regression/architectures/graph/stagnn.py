"""Spatio-temporal adaptive graph neural network for supervised RUL prediction.

Notes
-----
**STAGNN**

The STAGNN preset uses the supervised training plan. Temporal convolution,
attention and graph aggregation. The graph backbone consumes (batch, nodes,
time) floating tensors. Preset loaders transpose time-major sensor windows. The
bearing adapter extracts patch features and uses feature channels as graph
nodes. Jointly train graph convolution and attention, temporal convolution and
point readout using MSE.

The default components are model=STAGNN, regressor=linear. The configured loss
slots are supervised=mse, validation=mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.method_catalog`.

References
----------
Huang, He and Sick, Spatio-Temporal Attention Graph Neural Network for
Remaining Useful Life Prediction. https://arxiv.org/abs/2401.15964

"""

import torch
from rulforge.components.generic.rul_model import BaseRULModel
from rulforge.components._registry import build_regressor
from rulforge.components.direct_regression.architectures.graph.components.attention_network import GAT
from rulforge.components.direct_regression.architectures.graph.components.convolution import GCNLayer
from rulforge.components.direct_regression.architectures.graph.components.temporal_conv_net import TemporalConvNet
from rulforge.components.direct_regression.architectures.graph._stagnn_multi_head_temporal import MultiHeadTemporalEncoder


# Define the main model
class STAGNN(BaseRULModel):
    """Spatio-temporal adaptive graph neural network for sensor-window RUL
    prediction.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    hidden_dim : int
        Width of the hidden representation.
    output_dim : int
        Number of output features.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    threshold : float
        Minimum value used when thresholding graph connections.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.0``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, num_nodes, time_length, hidden_dim, output_dim, num_heads, threshold, dropout=0., regressor=None):
        """See the class documentation for initialization parameters."""
        super(STAGNN, self).__init__()
        self.threshold = threshold
        self.gcn1 = GCNLayer(time_length, hidden_dim, leaky_relu=True)
        self.gat1 = GAT(hidden_dim, hidden_dim, dropout=dropout, nheads=num_heads)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim, leaky_relu=True)
        self.gat2 = GAT(hidden_dim, hidden_dim, dropout=dropout, nheads=num_heads)


        self.tcn1 = TemporalConvNet(num_inputs=num_nodes, num_channels=[hidden_dim,hidden_dim], kernel_size=2)
        self.temporal_encoder1 = MultiHeadTemporalEncoder(num_heads, hidden_dim)
        self.tcn2 = TemporalConvNet(num_inputs=hidden_dim, num_channels=[output_dim,output_dim], kernel_size=2)
        self.temporal_encoder2 = MultiHeadTemporalEncoder(num_heads, output_dim)
        self.output_size = hidden_dim * output_dim
        self.fc = build_regressor(regressor or "linear", input_dim=self.output_size,
                                     input_kind="vector", prediction_kind="point_column")

    def create_adjacency_matrix(self, x):
        """Create adjacency matrix.

        Parameters
        ----------
        x : torch.Tensor
            Floating-point input to this layer.

        Returns
        -------
        torch.Tensor
            Binary adjacency matrix of shape (batch, nodes, nodes).
        """
        _, _, L = x.size()
        x = x.permute(0, 2, 1)  # (bs, L, N)
        mean_x = x.mean(dim=1, keepdim=True)
        x_centered = x - mean_x
        cov_matrix = torch.bmm(x_centered.permute(0, 2, 1), x_centered) / (L - 1)  # (bs, N, N)
        adj = (cov_matrix > self.threshold).float()
        return adj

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
        adj = self.create_adjacency_matrix(x)


        # First GCN and GAT layer
        x = self.gcn1(x, adj)
        x = self.gat1(x, adj)

        # Second GCN and GAT layer
        x = self.gcn2(x, adj)
        x = self.gat2(x, adj)

        # TCN and Temporal Encoder layers
        x = self.tcn1(x)
        x = self.temporal_encoder1(x)

        x = self.tcn2(x)
        x = self.temporal_encoder2(x)

        x = x.view(x.size(0), -1)  # Flatten
        return self.fc(x), x

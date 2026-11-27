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
:func:`rulforge.load_config`.

References
----------
Huang, He and Sick, Spatio-Temporal Attention Graph Neural Network for
Remaining Useful Life Prediction. https://arxiv.org/abs/2401.15964

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("STAGNN", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.registry import build_regressor

from rulforge.architectures.components.graph import GAT, GCNLayer

from rulforge.architectures.components.graph import TemporalConvNet

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadTemporalEncoder(nn.Module):
    """Aggregate temporal encodings from multiple heads.

    Parameters
    ----------
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    num_features : int
        Number of features represented per observation.
    """
    def __init__(self, num_heads, num_features):
        """See the class documentation for initialization parameters."""
        super(MultiHeadTemporalEncoder, self).__init__()
        self.num_heads = num_heads
        self.linears = nn.ModuleList([nn.Linear(num_features, 1) for _ in range(self.num_heads)])

    def forward(self, x):
        """Average the temporal encodings from all heads.

        Parameters
        ----------
        x : torch.Tensor
            Floating temporal features of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Mean temporal encoding with the same shape as x.
        """
        bs, _, L = x.size()
        outputs = []
        for i in range(self.num_heads):
            x_t = torch.transpose(x,-1,-2)
            temp = torch.sigmoid(self.linears[i](x_t)).view(bs, 1, L)
            temp = F.softmax(temp, dim=-1)
            output = temp * x
            outputs.append(output)
        outputs = torch.stack(outputs,0)
        return torch.mean(outputs,0)


# Define the main model
class STAGNN(nn.Module):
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
        """
        _, _, L = x.size()
        x = x.permute(0, 2, 1)  # (bs, L, N)
        mean_x = x.mean(dim=1, keepdim=True)
        x_centered = x - mean_x
        cov_matrix = torch.bmm(x_centered.permute(0, 2, 1), x_centered) / (L - 1)  # (bs, N, N)
        adj = (cov_matrix > self.threshold).float()
        return adj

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

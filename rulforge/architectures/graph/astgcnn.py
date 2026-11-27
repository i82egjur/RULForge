"""Adaptive spatial-temporal graph CNN for supervised RUL prediction.

Notes
-----
**ASTGCNN**

The ASTGCNN preset uses the supervised training plan. Adaptive adjacency,
Chebyshev graph layers and temporal convolutions. The graph backbone consumes
(batch, nodes, time) floating tensors. Preset loaders transpose time-major
sensor windows. The bearing adapter extracts patch features and uses feature
channels as graph nodes. Fit the gated temporal convolution, adaptive adjacency
and Chebyshev readout jointly with point MSE.

The default components are model=ASTGCNN, regressor=linear. The configured loss
slots are supervised=mse, validation=mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Zhang et al. (2020), Adaptive Spatio-Temporal Graph Convolutional Neural
Network for Remaining Useful Life Estimation.
https://doi.org/10.1109/IJCNN48605.2020.9206739

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("ASTGCNN", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
import torch
import torch.nn as nn

from rulforge.architectures.components.graph import ChebNet, TemporalConvNet
from rulforge.architectures.registry import build_regressor


class GatingMechanism(nn.Module):
    """Gate temporal convolution features using the original signal channels.

    Parameters
    ----------
    num_channels : int
        Width of the convolutional channel dimension.
    out_channels : int
        Number of channels produced by the layer.
    """
    def __init__(self, num_channels, out_channels):
        """See the class documentation for initialization parameters."""
        super(GatingMechanism, self).__init__()
        self.theta = nn.Linear(num_channels, out_channels)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, tcn_output):
        """Multiply temporal features by a learned tanh gate.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).
        tcn_output : torch.Tensor
            Temporal convolution features matching the shape of the projected gate.

        Returns
        -------
        torch.Tensor
            Gated features with the same shape as tcn_output.
        """
        z = torch.tanh(self.theta(x) + self.bias)

        return z * tcn_output


class construct_graph(nn.Module):
    """Build a learned distance adjacency for adaptive temporal graph
    convolution.

    Parameters
    ----------
    num_features : int
        Number of features represented per observation.
    """
    def __init__(self, num_features):
        """Initialize the construct graph component.

        Parameters
        ----------
        num_features : int
            Number of features represented per observation.
        """
        super(construct_graph, self).__init__()
        self.P = nn.Linear(num_features, num_features, bias=False)

    def forward(self, X):
        """Calculate the learned adaptive graph weights for each input window.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor-node features of shape (batch, nodes, num_features).

        Returns
        -------
        torch.Tensor
            Adjacency weights of shape (batch, nodes, nodes).
        """
        bs, N, f = X.size()
        X_flat = X.view(bs, N, f)
        P_X = self.P(X_flat)
        distances = (P_X.unsqueeze(1) - P_X.unsqueeze(2)).norm(p=2, dim=-1)
        adj_matrix = torch.exp(-distances)  # Gaussian Kernel
        return adj_matrix


class ASTGCNN(nn.Module):
    """Adaptive spatial-temporal graph CNN for sensor-window RUL prediction.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    encoder_out_dim : int
        Width of the hidden representation.
    output_dim : int
        Number of output features.
    K : int
        Number of graph propagation steps or polynomial terms.
    tcn_kernel : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``6``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, num_nodes, time_length, encoder_out_dim, output_dim, K, tcn_kernel=6, regressor=None):
        """See the class documentation for initialization parameters."""
        super(ASTGCNN, self).__init__()
        self.tcn = TemporalConvNet(num_nodes, [num_nodes,num_nodes], kernel_size=tcn_kernel)
        self.gate = GatingMechanism(time_length, encoder_out_dim)
        self.distance_module = construct_graph(encoder_out_dim)
        self.chebnet = ChebNet(encoder_out_dim, output_dim, K)
        self.output_size = output_dim
        self.fc = build_regressor(regressor or "linear", input_dim=self.output_size,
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
        tcn_out = self.tcn(X)

        gated_output = self.gate(X, tcn_out)

        adj_matrix = self.distance_module(gated_output)

        chebnet_out = self.chebnet(gated_output, adj_matrix)
        chebnet_out = chebnet_out.mean(dim=1)

        return self.fc(chebnet_out), chebnet_out

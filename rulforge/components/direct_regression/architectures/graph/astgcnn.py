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
:func:`rulforge.method_catalog`.

References
----------
Zhang et al. (2020), Adaptive Spatio-Temporal Graph Convolutional Neural
Network for Remaining Useful Life Estimation.
https://doi.org/10.1109/IJCNN48605.2020.9206739

"""

import torch.nn as nn
from rulforge.components.direct_regression.architectures.graph.components.chebyshev import ChebNet
from rulforge.components.direct_regression.architectures.graph.components.temporal_conv_net import TemporalConvNet
from rulforge.components._registry import build_regressor
from rulforge.components.generic.projectors.temporal_average import TemporalAverage
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components.direct_regression.architectures.graph._astgcnn_graph_gate import GatingMechanism
from rulforge.components.direct_regression.architectures.graph._astgcnn_gated_adjacency import construct_graph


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
    projector : str, mapping, torch.nn.Module, sequence or None
        Transform graph node features before the RUL head. The default averages across nodes.
    """
    def __init__(self, num_nodes, time_length, encoder_out_dim, output_dim, K, tcn_kernel=6, regressor=None, *,
                 projector="original"):
        """See the class documentation for initialization parameters."""
        super(ASTGCNN, self).__init__()
        self.tcn = TemporalConvNet(num_nodes, [num_nodes,num_nodes], kernel_size=tcn_kernel)
        self.gate = GatingMechanism(time_length, encoder_out_dim)
        self.distance_module = construct_graph(encoder_out_dim)
        self.chebnet = ChebNet(encoder_out_dim, output_dim, K)
        self.feature_size = output_dim
        if projector == "original":
            projector = TemporalAverage(time_dim=1)
        self.projector = ProjectorPipeline(projector, input_kind="graph_nodes",
                                           input_size=self.feature_size, source="ASTGCNN encoder")
        self.output_size = self.projector.output_size
        self.fc = build_regressor(regressor if regressor is not None else "linear",
                                  input_dim=self.output_size, input_kind=self.projector.output_kind,
                                  prediction_kind="point_column")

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
        features = self.projector(self.encode_features(X))
        return self.fc(features), features

    def encode_features(self, X):
        """Return the graph node feature tensor of shape (batch, nodes, features).

        Parameters
        ----------
        X : torch.Tensor
            Sensor windows arranged as (batch, nodes, time).

        Returns
        -------
        torch.Tensor
            Graph node features of shape (batch, nodes, output_dim).
        """
        gated = self.gate(X, self.tcn(X))
        adjacency = self.distance_module(gated)
        return self.chebnet(gated, adjacency)

"""Recurrent graph convolutional network with uncertainty estimation for supervised RUL prediction.

Notes
-----
**RGCNU**

The RGCNU preset uses the supervised training plan. The scale head is retained.
The benchmark fits point MSE and publishes point forecasts. The paper jointly
estimates RUL and data uncertainty. The graph backbone consumes (batch, nodes,
time) floating tensors. Preset loaders transpose time-major sensor windows. The
bearing adapter extracts patch features and uses feature channels as graph
nodes. Train the graph and recurrent streams with point MSE. For direct
architecture calls, train=True includes the unconstrained dispersion output.

The default components are model=RGCNU, regressor=linear,
scale_regressor=linear. The configured loss slots are supervised=mse,
validation=mse. Prediction returns a deterministic point vector (observations,)
in dataset RUL units. The named preset and dataset determine architecture
geometry, training options and which component substitutions are accepted.
Inspect the resolved settings with :func:`rulforge.load_config`.

References
----------
Zhu et al. (2023), RGCNU: Recurrent Graph Convolutional Network With
Uncertainty Estimation for Remaining Useful Life Prediction.
https://doi.org/10.1109/JAS.2023.123369

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("RGCNU", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.components.graph import GCNLayer

from rulforge.architectures.registry import build_regressor

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCL(nn.Module):
    """Apply graph propagation to the spatial correlation representation.

    Parameters
    ----------
    hidden_dim : int
        Width of the hidden representation.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    """
    def __init__(self, hidden_dim, dropout=0.5):
        """See the class documentation for initialization parameters."""
        super(SCL, self).__init__()
        self.gcn1 = GCNLayer(1, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.conv1d = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, X, A):
        """Propagate observations through the spatial correlation layers.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).
        A : torch.Tensor
            Graph weights of shape (batch * time, nodes, nodes).

        Returns
        -------
        torch.Tensor
            Spatial features of shape (batch, nodes, time), aligned with X.
        """
        bs, N, L = X.size()
        X = X.permute(0, 2, 1).reshape(bs * L, N, 1)  # (bs*L, N, 1)
        X = F.relu(self.gcn1(X, A))
        X = F.relu(self.gcn2(X, A))
        X = self.dropout(X)

        X = self.conv1d(X.permute(0, 2, 1)).permute(0, 2, 1)  # (bs*L, N, 1)
        X = X.reshape(bs, L, N).permute(0, 2, 1)  # (bs, N, L)
        return X


class TDL(nn.Module):
    """Encode temporal dependencies with a recurrent layer.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    """
    def __init__(self, num_nodes, encoder_hidden_dim):
        """See the class documentation for initialization parameters."""
        super(TDL, self).__init__()
        self.lstm = nn.LSTM(num_nodes, encoder_hidden_dim, batch_first=True)

    def forward(self, X):
        """Encode the sequence with the temporal recurrent layer.

        Parameters
        ----------
        X : torch.Tensor
            Floating spatial features of shape (batch, nodes, time).

        Returns
        -------
        torch.Tensor
            Temporal hidden states of shape (batch, time, encoder_hidden_dim).
        """
        X, _ = self.lstm(X.permute(0, 2, 1))  # (bs, f, L)
        return X


class FusionModule(nn.Module):
    """Fuse temporal and sensor features for point and dispersion heads.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    time_length : int
        Number of time steps expected per sequence.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    scale_regressor : str or mapping or None
        Registered scalar dispersion readout. None uses a linear head. Default
        is ``None``.
    """
    def __init__(self, num_nodes, encoder_hidden_dim, kernel_size, time_length, regressor=None, scale_regressor=None):
        """See the class documentation for initialization parameters."""
        super(FusionModule, self).__init__()
        self.cnn1 = nn.Conv1d(num_nodes, encoder_hidden_dim, kernel_size=1)
        self.cnn2 = nn.Conv1d(encoder_hidden_dim, encoder_hidden_dim, kernel_size=kernel_size, padding=0)
        self.output_size = encoder_hidden_dim * time_length
        self.fc1 = build_regressor(regressor or "linear", input_dim=self.output_size,
                                   input_kind="vector", prediction_kind="point_column")
        self.fc2 = build_regressor(scale_regressor or "linear", input_dim=self.output_size,
                                   input_kind="vector", prediction_kind="point_column")

    def forward(self, X, residual, return_latent=False):
        """Fuse the sensor and temporal branches and estimate point and dispersion
        values.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).
        residual : torch.Tensor
            Temporal features (batch, time, encoder_hidden_dim) added to the sensor
            projection.
        return_latent : bool
            Include latent coordinates with the main output. Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Point and raw dispersion columns (batch, 1), optionally with the
            flattened fused features.
        """
        X = self.cnn1(X)  # (bs, f, L)
        X = torch.transpose(X, -1, -2)

        M = X + residual  # Combine the features
        M = torch.transpose(M, -1, -2)

        pad = self.cnn2.kernel_size[0] - 1
        M = self.cnn2(F.pad(M, (pad // 2, pad - pad // 2)))
        # print(M.size())
        M = M.view(M.size(0), -1)
        pre = self.fc1(M)
        std = self.fc2(M)

        return (pre, std, M) if return_latent else (pre, std)

class adj_construction(nn.Module):
    """Build trainable adjacency from projected sensor time series.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    alpha : float
        Scalar coefficient used by the component.
    """
    def __init__(self, num_nodes, time_length, alpha):
        """Initialize the adj construction component.

        Parameters
        ----------
        num_nodes : int
            Number of sensor nodes in each input graph.
        time_length : int
            Number of time steps expected per sequence.
        alpha : float
            Scalar coefficient used by the component.
        """
        super(adj_construction, self).__init__()
        self.alpha = alpha
        self.trainable_theta1 = nn.Linear(time_length, num_nodes)
        self.trainable_theta2 = nn.Linear(time_length, num_nodes)
    def forward(self, X):
        """Construct adjacency from trainable projections of each sensor history.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time).

        Returns
        -------
        torch.Tensor
            Sensor adjacency of shape (batch, nodes, nodes).
        """
        alpha = self.alpha
        A1 = torch.tanh(alpha * self.trainable_theta1(X))
        A2 = torch.tanh(alpha * self.trainable_theta2(X))
        A = F.relu(torch.tanh(alpha * (torch.bmm(A1, A2.permute(0, 2, 1)) - torch.bmm(A2, A1.permute(0, 2, 1)))))

        return A


class RGCNU(nn.Module):
    """Recurrent graph convolutional network with uncertainty estimation for
    sensor-window RUL prediction.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    hidden_dim : int
        Width of the hidden representation.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    alpha : float
        Scalar coefficient used by the component.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    scale_regressor : str or mapping or None
        Registered scalar dispersion readout. None uses a linear head. Default
        is ``None``.
    """
    def __init__(self, num_nodes, time_length, hidden_dim, encoder_hidden_dim, kernel_size, alpha, dropout=0.5, regressor=None,
                 scale_regressor=None):
        """See the class documentation for initialization parameters."""
        super(RGCNU, self).__init__()
        self.time_length = time_length
        self.adj = adj_construction(num_nodes, time_length, alpha)
        self.scl = SCL(hidden_dim, dropout)
        self.tdl = TDL(num_nodes, encoder_hidden_dim)
        self.fusion = FusionModule(num_nodes, encoder_hidden_dim, kernel_size, time_length,
                                   regressor, scale_regressor)

        self.output_size = self.fusion.output_size

    def forward(self, X, train=False):
        """Predict RUL from the sensor graph.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.
        train : bool
            Include the unconstrained dispersion head output when true. Default is
            ``False``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Normalized point RUL of shape (batch, 1), or point RUL and the raw
            dispersion output of that shape when train is true.
        """
        return self._forward(X, train)[0]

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
        return self._forward(X, False)

    def _forward(self, X, train):
        bs, N, L = X.size()
        # Generate adjacency matrix

        A = self.adj(X)

        A = A.unsqueeze(1).expand(bs, L, N, N).reshape(bs * L, N, N)

        # Spatial correlation layer
        spatial_features = self.scl(X, A)
        # Temporal dependency layer
        temporal_features = self.tdl(spatial_features)
        # Fusion module
        pre, std, latent = self.fusion(X, temporal_features, return_latent=True)
        if train:
            return (pre, std), latent
        else:
            return pre, latent

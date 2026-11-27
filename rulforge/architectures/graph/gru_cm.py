"""Graph recurrent unit with a correlation module for supervised RUL prediction.

Notes
-----
**GRU_CM**

The GRU_CM preset uses the supervised training plan. Graph-conditioned gated
recurrent prediction. The graph backbone consumes (batch, nodes, time) floating
tensors. Preset loaders transpose time-major sensor windows. The bearing
adapter extracts patch features and uses feature channels as graph nodes. Learn
per-time-step graph messages, pool over sensors and fit the GRU point readout
using MSE.

The default components are model=GRU_CM, regressor=linear. The configured loss
slots are supervised=mse, validation=mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Gupta et al. (2020), Handling Variable-Dimensional Time Series with Graph
Neural Networks. https://arxiv.org/abs/2007.00411

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("GRU_CM", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.registry import build_regressor

import torch
import torch.nn as nn


class GNNLayer(nn.Module):
    """Exchange learned messages between sensor features at each time step.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_dim : int
        Number of output features.
    """
    def __init__(self, input_dim, output_dim):
        """See the class documentation for initialization parameters."""
        super(GNNLayer, self).__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * input_dim, output_dim),
            nn.ReLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(input_dim + output_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        """Compute graph attention across sensors at every time step.

        Parameters
        ----------
        x : torch.Tensor
            Floating features of shape (batch, time, sensors, input_dim).

        Returns
        -------
        torch.Tensor
            Graph-updated features of shape (batch, time, sensors, output_dim).
        """
        _, _, N, _ = x.size()

        # Prepare the node pairs
        x_i = x.unsqueeze(3).repeat(1, 1, 1, N, 1)
        x_j = x.unsqueeze(2).repeat(1, 1, N, 1, 1)

        # Concatenate the pairs
        edge_features = torch.cat([x_i, x_j], dim=-1)

        # Apply the edge MLP
        edge_features = self.edge_mlp(edge_features)

        # Sum edge features for each node
        edge_sum = edge_features.sum(dim=3)

        # Concatenate with original node features
        node_features = torch.cat([x, edge_sum], dim=-1)

        # Apply the node MLP
        node_features = self.node_mlp(node_features)

        return node_features


class GRUCM(nn.Module):
    """Graph recurrent unit with a correlation module for sensor-window RUL
    prediction.

    Parameters
    ----------
    time_length : int
        Number of time steps expected per sequence.
    num_nodes : int
        Number of sensor nodes in each input graph.
    gru_hidden_dim : int
        Width of the recurrent state. Default is ``128``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, time_length, num_nodes, gru_hidden_dim=128, dropout=0.2, regressor=None):
        """See the class documentation for initialization parameters."""
        super(GRUCM, self).__init__()
        hidden_dim = int(num_nodes/2)

        self.input_linear = nn.Linear(1, hidden_dim)
        self.dropout1 = nn.Dropout(dropout)

        self.gnn = GNNLayer(hidden_dim, hidden_dim)
        self.dropout2 = nn.Dropout(dropout)

        self.gru = nn.GRU(hidden_dim, gru_hidden_dim, batch_first=True)
        self.dropout3 = nn.Dropout(dropout)

        self.output_size = gru_hidden_dim*time_length
        self.output_linear = build_regressor(regressor or "linear", input_dim=self.output_size,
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
        x = x.permute(0, 2, 1).unsqueeze(-1)  # (bs, L, N, 1)

        # Initial linear transformation
        x = self.input_linear(x)  # (bs, L, N, input_dim)
        x = self.dropout1(x)

        # GNN Layer
        x = self.gnn(x)  # (bs, L, N, gnn_output_dim)
        x = self.dropout2(x)

        # max pooling over nodes
        x,_ = torch.max(x,2)  # (bs, L, gnn_output_dim)
        # GRU Layer
        x, _ = self.gru(x)  # (bs, L, gru_hidden_dim)
        x = self.dropout3(x)

        x = x.reshape(bs,-1)

        # Output linear layer
        return self.output_linear(x), x

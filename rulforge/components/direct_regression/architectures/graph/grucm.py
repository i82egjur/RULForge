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
:func:`rulforge.method_catalog`.

References
----------
Gupta et al. (2020), Handling Variable-Dimensional Time Series with Graph
Neural Networks. https://arxiv.org/abs/2007.00411

"""

import torch
import torch.nn as nn
from rulforge.components.generic.rul_model import BaseRULModel
from rulforge.components._registry import build_regressor
from rulforge.components.generic.encoders.recurrent import GRUEncoder
from rulforge.components.direct_regression.architectures.graph._grucm_propagation_layer import GNNLayer


class GRUCM(BaseRULModel):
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

        self.gru = GRUEncoder(hidden_dim, gru_hidden_dim)
        self.dropout3 = nn.Dropout(dropout)

        self.output_size = gru_hidden_dim*time_length
        self.output_linear = build_regressor(regressor or "linear", input_dim=self.output_size,
                                     input_kind="vector", prediction_kind="point_column")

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

"""Local-global correlation fusion graph network for supervised RUL prediction.

Notes
-----
**LOGO**

The LOGO preset uses the supervised training plan. Preserves the local and
global graph fusion with smoothness regularization. The bearing adapter shares
the configurable feature front end. The graph backbone consumes (batch, nodes,
time) floating tensors. Preset loaders transpose time-major sensor windows. The
bearing adapter extracts patch features and uses feature channels as graph
nodes. Fit point MSE with a weighted graph-smoothness penalty on the fused
adjacency and node features. Validation uses point MSE.

The default components are model=LOGO, regressor=linear. The configured loss
slots are supervised=mse, validation=mse, regularization=graph_smoothness.
Prediction returns a deterministic point vector (observations,) in dataset RUL
units. The named preset and dataset determine architecture geometry, training
options and which component substitutions are accepted. Inspect the resolved
settings with :func:`rulforge.load_config`.

Base preset options

* ``graph_training.theta`` (float, default 0.001)
  Weight of the graph-smoothness objective.
* ``graph_training.milestones`` (list of int, default [5, 10, 20, 25])
  Epochs for the multistep learning-rate scheduler.
* ``graph_training.gamma`` (float, default 0.5)
  Learning-rate multiplier at each milestone.

References
----------
Wang et al., Local–Global Correlation Fusion-Based Graph Neural Network for
Remaining Useful Life Prediction.
https://ieeexplore.ieee.org/abstract/document/10322866

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("LOGO", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.registry import build_regressor

from rulforge.architectures.components.graph import Bi_LSTM_Standard

from rulforge.architectures.components.graph import MessagePassing, dot_graph_construction, pcc_graph_construction

import torch
import torch.nn as nn
from collections import OrderedDict


class Graph_atten_block(nn.Module):
    """Fuse local and global graph correlations using attention.

    Parameters
    ----------
    num_node : int
        Number of sensor nodes in each input graph.
    out_dimension : int
        Number of output features.
    """
    def __init__(self, num_node, out_dimension):
        """Initialize the Graph atten block component.

        Parameters
        ----------
        num_node : int
            Number of sensor nodes in each input graph.
        out_dimension : int
            Number of output features.
        """
        super(Graph_atten_block, self).__init__()

        self.W_Z_T = nn.Linear(num_node, out_dimension)
        self.W_Z_G = nn.Linear(num_node, out_dimension)
        self.W_R_T = nn.Linear(num_node, num_node)
        self.W_R_G = nn.Linear(num_node, num_node)
        self.W_h_T = nn.Linear(num_node, num_node)
        self.W_h = nn.Linear(num_node, num_node)

    def forward(self, A_T, A_G):

        """Fuse local and global adjacency with learned attention.

        Parameters
        ----------
        A_T : torch.Tensor
            Local or global sensor adjacency, with shape (batch, nodes, nodes).
        A_G : torch.Tensor
            Local or global sensor adjacency, with shape (batch, nodes, nodes).

        Returns
        -------
        torch.Tensor
            Fused graph of shape (batch, nodes, nodes).
        """
        _, _, N = A_T.size()

        z = torch.sigmoid(self.W_Z_T(A_T)+ self.W_Z_G(A_G))

        r = torch.sigmoid(self.W_R_T(A_T)+ self.W_R_G(A_G))

        A_hat = torch.tanh(self.W_h_T(A_G) + self.W_h(r))

        A_final = (1-z)*A_T + z*A_hat

        eyes_like = torch.eye(N, device=A_final.device, dtype=A_final.dtype).unsqueeze(0)

        eyes_like_inf = eyes_like * 1e8

        A_final = A_final - eyes_like_inf

        A_final = torch.softmax(A_final, dim = -1)

        A_final = A_final+eyes_like

        return A_final

class LOGO(nn.Module):
    """Local-global correlation fusion graph network for sensor-window RUL
    prediction.

    Parameters
    ----------
    patch_size : int
        Number of input time steps in a patch.
    num_patch : int
        Number of temporal patches or windows expected by the model.
    num_nodes : int
        Number of sensor nodes in each input graph.
    hidden_dim : int
        Width of the hidden representation.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    dense_dims : sequence of int
        Widths of successive dense layers. Default is ``(16, 8)``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, patch_size, num_patch, num_nodes, hidden_dim, feature_extractor=None,
                 dropout=0.2, dense_dims=(16, 8), regressor=None):
        """See the class documentation for initialization parameters."""
        super(LOGO, self).__init__()
        self.feature_extractor = feature_extractor
        input_dimension = patch_size
        self.num_patch = num_patch
        self.patch_size = patch_size

        self.nonlin_map = nn.Linear(input_dimension, 2*input_dimension)

        self.MPNN = MessagePassing(2*input_dimension, input_dimension*3, k=1)

        self.TD = Bi_LSTM_Standard(input_dimension*3, 3*hidden_dim, None, dropout)

        self.graph_attn_blk = Graph_atten_block(num_nodes, num_nodes)

        self.fc = nn.Sequential(OrderedDict([
            ('fc1', nn.Linear(3* hidden_dim * num_patch*num_nodes, dense_dims[0])),
            ('relu1', nn.ReLU(inplace=True)),
            ('fc2', nn.Linear(*dense_dims)),
            ('relu2', nn.ReLU(inplace=True))
        ]))

        self.output_size = dense_dims[1]
        self.cls = build_regressor(regressor or "linear", input_dim=self.output_size,
                                     input_kind="vector", prediction_kind="point_column")

    def forward(self, X, return_regularization_inputs=False):
        """Predict RUL from the sensor graph.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.
        return_regularization_inputs : bool
            Include the node features and adjacency for graph smoothness with the
            prediction. Default is ``False``.

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch, 1) with the default head. When
            requested, return a pair containing the prediction and the node
            features and adjacency for graph smoothness.
        """
        return self._forward(X, return_regularization_inputs)[0]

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
        return self._forward(X)

    def _forward(self, X, GL=False):
        if self.feature_extractor is not None:
            X = self.feature_extractor(X.transpose(1, 2)).transpose(1, 2)
        bs, num_node, _ = X.size()
        global_correlations = pcc_graph_construction(X)


        X = torch.reshape(X, [bs, num_node, self.num_patch, self.patch_size])
        X = torch.transpose(X, 1, 2)
        global_correlations = global_correlations.unsqueeze(1).repeat(1, self.num_patch, 1, 1)

        bs, tlen, num_node, dimension = X.size() ### tlen = 1


        A_input = torch.reshape(X, [bs*tlen,num_node, dimension])
        A_input_ = self.nonlin_map(A_input)
        local_correlations = dot_graph_construction(A_input_)

        global_correlations = torch.reshape(global_correlations, [bs*tlen,num_node, num_node])
        correlations = self.graph_attn_blk(local_correlations,global_correlations)

        MPNN_output = self.MPNN(A_input_, correlations)

        MPNN_output = torch.reshape(MPNN_output, [bs, tlen,num_node, -1])

        TD_input = torch.reshape(MPNN_output, [bs, num_node*tlen, -1])

        TD_input = torch.transpose(TD_input,0,1)

        TD_output = self.TD(TD_input)

        TD_output = torch.transpose(TD_output, 0, 1)

        FC_input = torch.reshape(TD_output, [bs, -1])

        FC_output = self.fc(FC_input)

        output = self.cls(FC_output)

        if GL:
            return (output, (A_input, correlations)), FC_output
        else:
            return output, FC_output

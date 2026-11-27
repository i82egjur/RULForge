"""Spatial-temporal feature-attention network for supervised RUL prediction.

Notes
-----
**STFA**

The STFA preset uses the supervised training plan. The 14-channel C-MAPSS
sensor prior is dataset-specific. FEMTO1 expands a two-axis prior over
extracted features. The graph backbone consumes (batch, nodes, time) floating
tensors. Preset loaders transpose time-major sensor windows. The bearing
adapter extracts patch features and uses feature channels as graph nodes. Fit
graph attention over the supplied adjacency, temporal aggregation and a point
head using MSE.

The default components are model=STFA, regressor=linear. The configured loss
slots are supervised=mse, validation=mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Kong et al. (2022), Spatio-Temporal Fusion Attention: A Novel Approach for
Remaining Useful Life Prediction Based on Graph Neural Network. IEEE
Transactions on Instrumentation and Measurement 71, 1–12.

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("STFA", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.registry import build_regressor

from rulforge.architectures.components.graph import GAT

import torch
import torch.nn as nn
import torch.nn.functional as F
from rulforge.architectures.graph_input import prior_knowledge_graph


class STFA(nn.Module):
    """Spatial-temporal feature-attention network for sensor-window RUL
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
    output_dim : int
        Number of output features.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    adjacency : torch.Tensor or None
        Adjacency weights with trailing axes (nodes, nodes), and a leading
        batch axis for batched graphs. Default is ``None``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, patch_size, num_patch, num_nodes, hidden_dim, output_dim, encoder_hidden_dim, device, num_heads, dropout, adjacency=None, regressor=None):
        """See the class documentation for initialization parameters."""
        super(STFA, self).__init__()
        self.num_patch = num_patch
        self.patch_size = patch_size

        self.gat = GAT(patch_size, output_dim, nheads=num_heads, dropout=dropout, factorized=True, relu=True)
        self.v = nn.Linear(output_dim*num_nodes, 1)
        self.lstm = nn.LSTM(output_dim * num_nodes + num_patch, encoder_hidden_dim, batch_first=True)
        self.output_size = encoder_hidden_dim
        self.fc = build_regressor(regressor or "linear", input_dim=self.output_size,
                                     input_kind="vector", prediction_kind="point_column")
        adjacency = (prior_knowledge_graph(device) if adjacency is None else
                     torch.as_tensor(adjacency, dtype=torch.float32, device=device))
        if tuple(adjacency.shape) != (num_nodes, num_nodes):
            raise ValueError("STFA requires a prior with one row and column per node")
        self.register_buffer("adj", adjacency)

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
        bs, num_node, _ = x.size()
        x = torch.reshape(x, [bs, num_node, self.num_patch, self.patch_size])
        x = torch.transpose(x, 1, 2)


        bs, T, N, f = x.size()
        # print(x.size())
        adj = self.adj
        # GAT for each graph in the sequence
        x = x.reshape(bs * T, N, f)  # Reshape to (bs*T, N, f)
        # x = x.permute(1, 0, 2)  # Permute to (N, bs*T, f) for GAT
        adj = adj.unsqueeze(0).expand(bs * T, -1, -1)  # Repeat adj for batch
        gat_output = self.gat(x, adj)  # (N, bs*T, out_features*num_heads)
        # gat_output = gat_output.permute(1, 0, 2)  # (bs*T, N, out_features*num_heads)
        gat_output = gat_output.view(bs, T, N, -1)  # (bs, T, N, out_features*num_heads)

        # Concatenate node features
        concat_features = gat_output.view(bs, T, -1)  # (bs, T, N*out_features*num_heads)

        # ASE Module
        tanh_features = torch.tanh(concat_features)  # (bs, T, N*out_features*num_heads)
        ase_weights = F.softmax(self.v(tanh_features),-1)  # (bs, T, N*out_features*num_heads)
        global_feature = ase_weights.view(bs,-1)  # (bs, N*out_features*num_heads)
        #
        # # Concatenate global feature with original GAT output
        final_features = torch.cat([global_feature.unsqueeze(1).repeat(1, T, 1), concat_features],
                                   dim=-1)  # (bs, T, 2*N*out_features*num_heads)
        #
        # # LSTM
        lstm_output, _ = self.lstm(final_features)  # (bs, T, lstm_hidden_size)
        latent = lstm_output[:, -1, :]
        return self.fc(latent), latent

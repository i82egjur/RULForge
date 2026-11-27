"""Spatio-temporal graph neural network for supervised RUL prediction.

Notes
-----
**STGNN**

The STGNN preset uses the supervised training plan. Top-k adjacency and
Chebyshev aggregation. The graph backbone consumes (batch, nodes, time)
floating tensors. Preset loaders transpose time-major sensor windows. The
bearing adapter extracts patch features and uses feature channels as graph
nodes. Fit Chebyshev graph filtering, GRU aggregation and point regression
jointly using MSE.

The default components are model=STGNN, regressor=linear. The configured loss
slots are supervised=mse, validation=mse. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

References
----------
Liu et al. (2023), Condition monitoring of wind turbines with the
implementation of spatio-temporal graph neural network. Engineering
Applications of Artificial Intelligence 121, 106000.
https://doi.org/10.1016/j.engappai.2023.106000

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("STGNN", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from rulforge.architectures.registry import build_regressor

from rulforge.architectures.components.graph import ChebNet

import torch
import torch.nn as nn


# Gaussian kernel weight function to compute adjacency matrix
def compute_adjacency_matrix(input, top_k):
    """Keep the strongest Gaussian-kernel neighbors for each sensor node.

    Parameters
    ----------
    input : torch.Tensor
        Floating patch features of shape (batch, patches, nodes, features).
    top_k : int
        Maximum number of neighbors retained during graph construction.
    """
    bs, L, N, f = input.size()

    # Compute pairwise distances using broadcasting
    input_flat = input.reshape(bs * L, N, f)
    distances = (input_flat.unsqueeze(1) - input_flat.unsqueeze(2)).norm(p=2, dim=-1)

    # Compute similarities using the Gaussian kernel
    similarities = torch.exp(-distances ** 2)
    similarities = similarities.view(bs, L, N, N)

    # Retain top-k similarities
    topk_indices = similarities.topk(k=top_k, dim=-1)[1]
    topk_mask = torch.zeros_like(similarities)
    topk_mask.scatter_(-1, topk_indices, 1)
    adjacency_matrix = similarities * topk_mask

    return adjacency_matrix


# ChebNet class provided by user


class STGNN(nn.Module):
    """Spatio-temporal graph neural network for sensor-window RUL prediction.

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
    K : int
        Number of graph propagation steps or polynomial terms.
    top_k : int
        Maximum number of neighbors retained during graph construction.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, patch_size, num_patch, num_nodes, hidden_dim, K, top_k, regressor=None):
        """See the class documentation for initialization parameters."""
        super(STGNN, self).__init__()
        self.num_patch = num_patch
        self.patch_size = patch_size

        self.top_k = top_k
        self.chebnet = ChebNet(patch_size, hidden_dim, K)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.output_size = hidden_dim*num_patch*num_nodes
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
        bs, num_node, _ = x.size()


        x = torch.reshape(x, [bs, num_node, self.num_patch, self.patch_size])
        x = torch.transpose(x, 1, 2)

        bs, L, N, f = x.size()

        # Compute adjacency matrix for each graph
        adj_matrix = compute_adjacency_matrix(x, self.top_k)

        # Reshape input for ChebNet
        x_reshaped = x.reshape(bs * L, N, f)
        adj_matrix_reshaped = adj_matrix.view(bs * L, N, N)

        # Process each graph with ChebNet
        chebnet_output = self.chebnet(x_reshaped, adj_matrix_reshaped)

        # Reshape output for GRU
        chebnet_output_reshaped = chebnet_output.view(bs, L, N, -1).permute(0, 2, 1, 3).contiguous()
        chebnet_output_reshaped = chebnet_output_reshaped.view(bs * N, L, -1)

        # Process sequences with GRU
        gru_output, _ = self.gru(chebnet_output_reshaped)

        # Take the last output of GRU
        final_output = gru_output.reshape(bs, -1)
        #
        # # Fully connected layer to predict RUL
        return self.fc(final_output), final_output

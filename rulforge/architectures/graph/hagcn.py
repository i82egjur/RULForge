"""Hierarchical attention graph convolutional network for supervised RUL prediction.

Notes
-----
**HAGCN**

The HAGCN preset uses the supervised training plan. Retains graph pooling and
its KL auxiliary objective. The graph backbone consumes (batch, nodes, time)
floating tensors. Preset loaders transpose time-major sensor windows. The
bearing adapter extracts patch features and uses feature channels as graph
nodes. Train against point MSE plus a weighted sum of three pooling KL
penalties. Validation uses point MSE.

The default components are model=HAGCN, regressor=dense_column. The configured
loss slots are supervised=mse, validation=mse, regularization=kl_div.
Prediction returns a deterministic point vector (observations,) in dataset RUL
units. The named preset and dataset determine architecture geometry, training
options and which component substitutions are accepted. Inspect the resolved
settings with :func:`rulforge.load_config`.

Base preset options

* ``graph_training.alpha`` (int, default 100)
  Weight of the summed pooling KL.

References
----------
Li et al. (2021), Hierarchical attention graph convolutional network to fuse
multi-sensor signals for remaining useful life prediction.
https://doi.org/10.1016/j.ress.2021.107878

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("HAGCN", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""

from rulforge.architectures.registry import build_regressor

from rulforge.architectures.components.graph import Bi_LSTM_Standard

import torch
import torch.nn as nn
import torch.nn.functional as F

class GINLayer(nn.Module):
    """Apply graph isomorphism aggregation and projection.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    """
    def __init__(self, input_dim, hidden_dim):
        """See the class documentation for initialization parameters."""
        super(GINLayer, self).__init__()
        self.eps = nn.Parameter(torch.Tensor([0]))
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, adj):
        # x is (bs, N, f)
        # adj is (bs, N, N)
        """Aggregate the adjacency-weighted node features and project them.

        Parameters
        ----------
        x : torch.Tensor
            Floating node features of shape (batch, nodes, features).
        adj : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Updated nodes of shape (batch, nodes, hidden_dim).
        """
        x_in = x
        adj_in = adj

        out = torch.bmm(adj_in, x_in) + (1 + self.eps) * x_in
        out = self.mlp(out)
        return out

class SAGPool(nn.Module):
    """Score and retain a subset of nodes with regularized attention pooling.

    Parameters
    ----------
    input_dimension : int
        Number of input features.
    output_dimension : int
        Number of output features.
    n : int
        Number of items selected for the operation.
    """
    def __init__(self, input_dimension, output_dimension, n):
        """See the class documentation for initialization parameters."""
        super(SAGPool, self).__init__()
        self.rank = nn.Linear(input_dimension, 1)
        self.model = nn.Linear(input_dimension, output_dimension)
        self.n = n

        # Define the MLP for computing prior self-attention scores
        self.mlp = nn.Sequential(
            nn.Linear(input_dimension, input_dimension // 2),
            nn.ReLU(),
            nn.Linear(input_dimension // 2, 1)
        )

    def forward(self, X, A):
        """Select graph nodes and retain the scores used for KL regularization.

        Parameters
        ----------
        X : torch.Tensor
            Floating node features of shape (batch, nodes, features).
        A : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        tuple
            Pooled node features (batch, selected_nodes, output_dimension), pooled
            adjacency (batch, selected_nodes, selected_nodes), and pooling KL
            inputs.
        """
        x_in = X
        A_in = A

        # Compute the output using the adjacency matrix
        x_out = torch.bmm(A_in, x_in)
        x_out = F.leaky_relu(self.model(x_out))

        # Compute prior self-attention scores using the MLP
        P = self.mlp(X)
        P = torch.softmax(P, dim=1)
        P = P.squeeze()

        # Compute scores using self.rank
        x_score = torch.bmm(A, X)
        score = torch.softmax(self.rank(x_score), 1)
        score = score.squeeze()

        # Sort and select top-k nodes based on the score
        _, idx = torch.sort(score, descending=True, dim=1)
        topk = idx[:, :self.n]

        bat_id = torch.arange(X.size(0), device=X.device).unsqueeze(1)
        x_out = x_out[bat_id, topk]
        A_out = A_in[bat_id, topk]
        A_out = torch.transpose(A_out, 1, 2)
        A_out = A_out[bat_id, topk]

        return x_out, A_out, (P.log(), score)

def cosine_distance(matrix1):
    """Calculate pairwise normalized cosine similarities.

    Parameters
    ----------
    matrix1 : torch.Tensor
        Floating node vectors of shape (batch, nodes, features).
    """
    matrix1_ = torch.matmul(matrix1, matrix1.transpose(-1, -2))
    matrix1_norm = torch.sqrt(torch.sum(matrix1 ** 2, -1))
    matrix1_norm = matrix1_norm.unsqueeze(-1)
    cosine_distance = matrix1_ / (torch.matmul(matrix1_norm, matrix1_norm.transpose(-1, -2)))
    return cosine_distance

class HAGCN(nn.Module):
    """Hierarchical attention graph convolutional network for sensor-window RUL
    prediction.

    Parameters
    ----------
    patch_size : int
        Number of input time steps in a patch.
    num_patch : int
        Number of temporal patches or windows expected by the model.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    hidden_dim : int
        Width of the hidden representation.
    output_dim : int
        Number of output features.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    pool_nodes : sequence of int
        Numbers of nodes retained by successive pooling layers. Default is
        ``(10, 5, 1)``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, patch_size, num_patch, encoder_hidden_dim, hidden_dim, output_dim, dropout=0.2, pool_nodes=(10, 5, 1), regressor=None):
        """See the class documentation for initialization parameters."""
        super(HAGCN, self).__init__()
        self.patch_size = patch_size
        self.num_patch = num_patch

        self.TD = Bi_LSTM_Standard(patch_size, encoder_hidden_dim, None, dropout)
        self.gin1 = GINLayer(encoder_hidden_dim, hidden_dim)
        self.gnn1 = SAGPool(hidden_dim, hidden_dim, pool_nodes[0])
        self.gin2 = GINLayer(hidden_dim, hidden_dim)
        self.gnn2 = SAGPool(hidden_dim, hidden_dim, pool_nodes[1])
        self.gin3 = GINLayer(hidden_dim, hidden_dim)
        self.gnn3 = SAGPool(hidden_dim, hidden_dim, pool_nodes[2])

        self.output_size = hidden_dim * 3 * num_patch
        self.fc = build_regressor(
            regressor or "dense_column", input_dim=self.output_size,
            input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(output_dim,))))

    def forward(self, X, return_regularization_inputs=False):
        """Predict RUL from the sensor graph.

        Parameters
        ----------
        X : torch.Tensor
            Floating sensor windows of shape (batch, nodes, time). Nodes represent
            raw or extracted sensor channels.
        return_regularization_inputs : bool
            Include the three pooling KL input pairs with the prediction. Default
            is ``False``.

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch, 1) with the default head. When
            requested, return a pair containing the prediction and the three
            pooling KL input pairs.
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

    def _forward(self, X, train = False):
        bs, num_node, _ = X.size()

        X = torch.reshape(X, [bs, num_node, self.num_patch, self.patch_size])
        X = torch.transpose(X, 1, 2)

        bs, tlen, num_node, dimension = X.size()

        X = torch.transpose(X, 1, 2)
        X = torch.reshape(X, [bs * num_node, tlen, dimension])
        X = torch.transpose(X, 1, 0)

        TD_output = self.TD(X)
        X = torch.transpose(TD_output, 1, 0)
        X = torch.reshape(X, [bs, num_node, tlen, -1])
        X = torch.transpose(X, 1, 2)

        A_input_ = torch.reshape(X, [bs * tlen, num_node, -1])
        adj0 = cosine_distance(A_input_)

        # Apply GIN layer and SAGPool layer sequentially
        gin_output1 = self.gin1(A_input_, adj0)
        out1, Adj1, kl_div1 = self.gnn1(gin_output1, adj0)

        gin_output2 = self.gin2(out1, Adj1)
        out2, Adj2, kl_div2 = self.gnn2(gin_output2, Adj1)

        gin_output3 = self.gin3(out2, Adj2)
        out3, _, kl_div3 = self.gnn3(gin_output3, Adj2)

        # Concatenate the outputs of the GIN+SAGPool layers

        out1 = torch.mean(out1,1)
        out2 = torch.mean(out2,1)
        out3 = torch.mean(out3,1)

        out = torch.cat([out1, out2, out3], dim=-1).squeeze()
        out = torch.reshape(out, [bs, -1])

        output = self.fc(out)

        if train:
            return (output, (kl_div1, kl_div2, kl_div3)), out
        else:
            return output, out

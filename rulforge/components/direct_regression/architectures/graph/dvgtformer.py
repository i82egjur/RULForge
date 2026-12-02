"""Dual-view graph transformer for RUL.

Notes
-----
**DVGTformer**

The DVGTformer preset uses the supervised training plan. Uses separate Pearson
spatial and temporal graphs and a point RUL head. The graph backbone consumes
(batch, nodes, time) floating tensors. Preset loaders transpose time-major
sensor windows. The bearing adapter extracts patch features and uses feature
channels as graph nodes. Jointly fit the temporal and spatial correlation
attention blocks and point readout by MSE.

The default components are model=DVGTformer, regressor=dense_column. The
configured loss slots are supervised=mse, validation=mse. Prediction returns a
deterministic point vector (observations,) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.method_catalog`.

References
----------
Wang et al. (2024), DVGTformer: A dual-view graph Transformer to fuse multi-
sensor signals for remaining useful life prediction.
https://www.sciencedirect.com/science/article/pii/S0888327023008439

"""

import math
import torch
from torch import nn

from rulforge.components.direct_regression.architectures.graph._dvgtformer_graph_view_attention import GraphViewAttention
from rulforge.components.direct_regression.architectures.graph.components.construction import pcc_graph_construction
from rulforge.components._registry import build_regressor


class DVGTformer(nn.Module):
    """Dual-view graph transformer for sensor-window RUL prediction.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    time_length : int
        Number of time steps expected per sequence.
    d_model : int
        Width of the embedding.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    lambda_param : float
        Coefficient controlling the graph contribution to attention.
    d_ff : int
        Hidden width of the feed-forward sublayer.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    num_blocks : int
        Number of stacked layers or blocks.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    """
    def __init__(self, num_nodes, time_length, d_model, num_heads, lambda_param, d_ff, dropout, num_blocks, feature_extractor=None, regressor=None):
        """See the class documentation for initialization parameters."""
        super(DVGTformer, self).__init__()
        self.feature_extractor = feature_extractor
        self.d_model = d_model
        self.num_heads = num_heads
        self.lambda_param = lambda_param
        self.num_blocks = num_blocks

        #self.norm = nn.BatchNorm1d(num_nodes)
        self.norm = nn.LayerNorm(num_nodes)


        self.linear_t = nn.Linear(time_length, time_length)
        self.linear_x = nn.Linear(num_nodes, num_nodes)

        self.t_v = nn.Parameter(torch.randn(1, 1, num_nodes))
        self.x_v = nn.Parameter(torch.randn(1, time_length + 1, 1))

        self.positional_encoding = self.create_positional_encoding(time_length + 1, num_nodes + 1)

        self.tvgtformer_blocks = nn.ModuleList(
            GraphViewAttention(num_nodes + 1, d_model[0], num_heads, lambda_param, d_ff[0], dropout, temporal=True)
            for _ in range(num_blocks))
        self.svgtformer_blocks = nn.ModuleList(
            GraphViewAttention(time_length + 1, d_model[1], num_heads, lambda_param, d_ff[1], dropout, temporal=False)
            for _ in range(num_blocks))


        self.output_size = (time_length + 1) * (num_nodes + 1)
        self.output_layer = build_regressor(
            regressor or "dense_column", input_dim=self.output_size,
            input_kind="vector", prediction_kind="point_column",
            defaults=("dense_column", dict(hidden_dims=(100,), activation="gelu")))

    def create_positional_encoding(self, N, d_model):
        """Create positional encoding.

        Parameters
        ----------
        N : int
            Number of positions encoded.
        d_model : int
            Width of the embedding.

        Returns
        -------
        torch.Tensor
            Position features of shape (1, N, d_model).
        """
        pos_encoding = torch.zeros(N, d_model)
        for pos in range(N):
            for i in range(0, d_model - 1, 2):
                pos_encoding[pos, i] = math.sin(pos / (10000 ** ((2 * i) / d_model)))
                pos_encoding[pos, i + 1] = math.cos(pos / (10000 ** ((2 * i) / d_model)))
        return pos_encoding.unsqueeze(0)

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
        if self.feature_extractor is not None:
            X = self.norm(self.feature_extractor(X.transpose(1, 2))).transpose(1, 2)

        bs = X.size(0)
        X = self.linear_t(X)
        X = torch.transpose(X, -1, -2)  # (bs, L, N)
        X = self.linear_x(X)

        X = torch.cat([X, self.t_v.expand(bs, -1, -1)], dim=1)  # (bs, L, N+1)
        X = torch.cat([X, self.x_v.expand(bs, -1, -1)], dim=-1)  # (bs, L+1, N+1)
        A_temp = pcc_graph_construction(X, min_norm_product=1e-12)
        A_spat = pcc_graph_construction(X.transpose(-1, -2), min_norm_product=1e-12)

        X += self.positional_encoding[:, :X.size(1), :X.size(2)].to(X.device)  # (bs, L+1, N+1)

        for block_i in range(self.num_blocks):
            # print(X.size())
            X = self.tvgtformer_blocks[block_i](X, A_temp)
            X = torch.transpose(X, 1, 2)  # Transpose for spatial module input
            X = self.svgtformer_blocks[block_i](X, A_spat)
            X = torch.transpose(X, 1, 2)  # Transpose for spatial module input


        X = X.reshape(bs, -1)  # Flatten the tensor
        return self.output_layer(X), X

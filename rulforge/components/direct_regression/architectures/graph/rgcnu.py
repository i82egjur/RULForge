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
Inspect the resolved settings with :func:`rulforge.method_catalog`.

References
----------
Zhu et al. (2023), RGCNU: Recurrent Graph Convolutional Network With
Uncertainty Estimation for Remaining Useful Life Prediction.
https://doi.org/10.1109/JAS.2023.123369

"""

import torch.nn as nn
from rulforge.components.direct_regression.architectures.graph._rgcnu_spatial_correlation import SCL
from rulforge.components.direct_regression.architectures.graph._rgcnu_temporal_dependency import TDL
from rulforge.components.direct_regression.architectures.graph._rgcnu_feature_fusion import FusionModule
from rulforge.components.direct_regression.architectures.graph._rgcnu_learned_adjacency import adj_construction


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

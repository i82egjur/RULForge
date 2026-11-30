import torch
import torch.nn as nn
import torch.nn.functional as F
from rulforge.architectures.registry import build_regressor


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

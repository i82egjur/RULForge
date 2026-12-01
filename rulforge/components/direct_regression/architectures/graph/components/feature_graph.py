"""Adapt graph input axes and geometry to the configured feature extractor."""
import math

import numpy as np
import torch
from torch import nn


class FeatureGraph(nn.Module):
    """Apply a feature extractor before a sensor graph network.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels).
    """
    def __init__(self, model, feature_extractor):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.model = model
        self.feature_extractor = feature_extractor

    def forward(self, x, **kwargs):
        """Extract sensor features and evaluate the wrapped graph model.

        Parameters
        ----------
        x : torch.Tensor
            Raw floating windows in graph layout (batch, sensors, samples).
        **kwargs : dict
            Keyword options passed through to the component or operation.

        Returns
        -------
        torch.Tensor or tuple
            Output of the wrapped graph model after mapping sensor and patch
            features to nodes.
        """
        return self.model(self._features(x), **kwargs)

    @property
    def output_size(self):
        """Return the wrapped model's latent width.

        Returns
        -------
        int
            Latent feature width advertised by the wrapped graph module.
        """
        return self.model.output_size

    def predict_with_representation(self, x):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Raw floating windows in graph layout (batch, sensors, samples).

        Returns
        -------
        tuple
            Prediction and the corresponding readout representation, with the batch
            axis first.
        """
        return self.model.predict_with_representation(self._features(x))

    def _features(self, x):
        return self.feature_extractor(x.transpose(1, 2)).transpose(1, 2)

    @staticmethod
    def graph_feature_config(method, config, length, channels, feature_extractor, sensor_adjacency=None):
        """Resolve graph dimensions after applying the selected feature extractor.

        Parameters
        ----------
        method : str
            Case-sensitive method preset name from
            :func:`rulforge.available_methods`.
        config : mapping
            Resolved configuration containing the options for this operation.
        length : int
            Raw time samples before feature extraction.
        channels : int
            Number of signal channels after any feature extraction.
        feature_extractor : torch.nn.Module or None
            Optional transform from raw floating windows (batch, time, channels) to
            feature windows (batch, patches, feature_channels).
        sensor_adjacency : array-like or None
            Square raw sensor adjacency to expand over feature channels for STFA.
            Default is ``None``.

        Returns
        -------
        dict
            Copied architecture options with updated geometry and, when applicable,
            expanded STFA adjacency.
        """
        config = dict(config)
        raw_channels = channels
        if feature_extractor is not None:
            length, channels = feature_extractor.output_shape(length, channels)
        for dimension in ("num_node", "num_nodes"):
            if dimension in config:
                config[dimension] = channels
        if feature_extractor is None:
            if method == "STFA" and sensor_adjacency is not None:
                config["adjacency"] = sensor_adjacency
            return config
        if method == "STFA":
            prior = (FeatureGraph.prior_knowledge_graph("cpu") if sensor_adjacency is None
                     else torch.as_tensor(sensor_adjacency, dtype=torch.float32))
            if tuple(prior.shape) != (raw_channels, raw_channels):
                raise ValueError("Supply an STFA sensor prior of shape (raw_channels, raw_channels)")
            width = feature_extractor.features_per_channel
            config["adjacency"] = prior.reshape(raw_channels, 1, raw_channels, 1).expand(
                raw_channels, width, raw_channels, width).reshape(channels, channels).tolist()
        if "time_length" in config:
            config["time_length"] = length
        if method == "ASTGCNN":
            config["encoder_out_dim"] = length
        if "num_patch" in config:
            count = math.gcd(length, config["num_patch"])
            if method == "FC_STGNN" and count < 2:
                if length < 2:
                    raise ValueError("FC_STGNN requires at least two feature steps")
                count = length
            config.update(num_patch=count, patch_size=length // count)
        if method == "FC_STGNN":
            kernel = config["encoder_conv_kernel"]
            config["encoder_time_out"] = config["patch_size"] + 2 * (kernel // 2) + 4 - 2 * kernel
            windows = config["moving_window"]
            strides = config["stride"]
            config["num_windows"] = sum((count - window) // stride + 1
                                        for window, stride in zip(windows, strides))
        elif method == "HierCorrPool":
            pooled = count
            for _ in range(3):
                pooled = (pooled + 1) // 2 + 1
            config["encoder_conv_kernel"] = pooled * 4
        elif method == "STGNN":
            config["top_k"] = min(config["top_k"], channels)
        return config

    @staticmethod
    def prior_knowledge_graph(device):
        """Construct the C-MAPSS sensor prior on the requested device.

        Parameters
        ----------
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.

        Returns
        -------
        torch.Tensor
            Symmetric float32 adjacency of shape (14, 14), using the C-MAPSS sensor
            order.
        """
        adj_matrix = np.zeros((14, 14), dtype=int)

        # List of connections
        connections = [[1, 2], [1, 12], [1, 4], [1, 9], [1, 5], [1, 3],
                       [2, 4], [2, 7], [2, 8], [2, 13], [3, 14], [3, 13],
                       [3, 10], [3, 6], [4, 7], [4, 8], [5, 9], [5, 11],
                       [6, 10], [7, 8], [8, 13], [9, 11]]

        # Fill the adjacency matrix
        for connection in connections:
            i, j = connection
            adj_matrix[i-1][j-1] = 1
            adj_matrix[j-1][i-1] = 1

        adj_matrix = torch.from_numpy(adj_matrix).to(device=device, dtype=torch.float32)
        return adj_matrix


graph_feature_config = FeatureGraph.graph_feature_config
prior_knowledge_graph = FeatureGraph.prior_knowledge_graph

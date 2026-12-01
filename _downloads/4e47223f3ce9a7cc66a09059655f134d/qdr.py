"""Temporal encoders for the QDR-RUL experiment and its matched controls."""

import math
import torch
from torch import nn
from rulforge.components.generic.projectors.temporal_average import TemporalAverage
from rulforge.components.generic.projectors.dense_layer import DenseProjection
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.feature_sequential import FeatureSequential
from rulforge.components.generic.encoders.hybrid.qdr.reuploading_circuit import ReuploadingCircuit


class CompactTemporalEncoder(BaseEncoder):
    """Shared temporal front end with interchangeable vector bottlenecks.

    Parameters
    ----------
    input_shape : tuple of int
        Input window shape (time, channels).
    width : int
        Number of temporal convolution filters.
    qubits : int
        Number of simulated qubits and width of the final vector.
    blocks : int
        Number of circuit blocks in the quantum bottleneck.
    bottleneck : str
        Quantum, Fourier or MLP mapping applied after the shared temporal features.
    hidden : int
        Hidden width of the MLP bottleneck.
    dropout : float
        Drop probability on the pooled temporal features.
    entangle : bool
        Enable entangling operations in the quantum circuit.
    reupload : bool
        Reapply the input rotations between quantum blocks.
    """

    output_kind = "vector"
    feature_kind = "channel_first_sequence"

    def __init__(self, input_shape, width=8, qubits=4, blocks=2, bottleneck="quantum",
                 hidden=16, dropout=0., entangle=True, reupload=True):
        super().__init__()
        self.output_size = qubits
        self.bottleneck = bottleneck
        self.feature_size = width
        self.temporal = FeatureSequential(
            nn.Conv1d(input_shape[1], width, kernel_size=3, padding=1),
            nn.Tanh(), TemporalAverage(bins=2), nn.Dropout(dropout), feature_end=2,
        )
        self.project = nn.Linear(2 * width, qubits)
        if bottleneck == "quantum":
            self.mapping = ReuploadingCircuit(qubits, blocks, entangle, reupload)
        elif bottleneck == "fourier":
            self.mapping = nn.Linear(2 * qubits, qubits)
        elif bottleneck in ("mlp", "matched_mlp"):
            self.mapping = DenseProjection(qubits, qubits, (hidden,), activation="tanh")
        else:
            raise ValueError("Unknown bottleneck: " + bottleneck)

    def encode_features(self, windows):
        """Return the temporal map before adaptive pooling and the bottleneck.

        Parameters
        ----------
        windows : torch.Tensor
            Sensor windows arranged as (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Temporal feature map of shape (batch, width, time).
        """
        return self.temporal.encode_features(windows.transpose(1, 2))

    def forward(self, windows):
        """Transform the encoded representation.

        Parameters
        ----------
        windows : torch.Tensor
            Sensor windows arranged as (batch, time, channels).

        Returns
        -------
        torch.Tensor
            One bottleneck vector per window, with shape (batch, qubits).
        """
        angles = math.pi * self.project(self.temporal(windows.transpose(1, 2)).reshape(len(windows), -1)).tanh()
        if self.bottleneck == "fourier":
            angles = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.mapping(angles)

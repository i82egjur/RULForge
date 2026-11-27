"""Temporal encoders for the QDR-RUL experiment and its matched controls."""
import math

import torch
from torch import nn


class ReuploadingCircuit(nn.Module):
    """Differentiable TorchQuantum state-vector circuit with exact Z readout."""

    def __init__(self, qubits, blocks, entangle=True, reupload=True):
        super().__init__()
        import torchquantum as tq
        import torchquantum.functional as gates

        self.tq, self.gates = tq, gates
        self.qubits, self.blocks = qubits, blocks
        self.entangle, self.reupload = entangle, reupload
        self.rotations = nn.Parameter(torch.empty(blocks, qubits, 2).uniform_(-0.5, 0.5))
        self.measure = tq.MeasureAll(tq.PauliZ)

    def forward(self, angles):
        device = self.tq.QuantumDevice(n_wires=self.qubits, bsz=len(angles), device=angles.device)
        for block, rotations in enumerate(self.rotations):
            for wire in range(self.qubits):
                if block == 0 or self.reupload:
                    self.gates.ry(device, wires=wire, params=angles[:, wire])
                # RZ precedes RY so even the last block's phase affects Z readout.
                self.gates.rz(device, wires=wire, params=rotations[wire, 0])
                self.gates.ry(device, wires=wire, params=rotations[wire, 1])
            if self.entangle:
                for wire in range(self.qubits):
                    self.gates.cnot(device, wires=[wire, (wire + 1) % self.qubits])
        return self.measure(device)


class CompactTemporalEncoder(nn.Module):
    """Shared temporal front end with interchangeable vector bottlenecks."""

    output_kind = "vector"

    def __init__(self, input_shape, width=8, qubits=4, blocks=2, bottleneck="quantum",
                 hidden=16, dropout=0., entangle=True, reupload=True):
        super().__init__()
        self.output_size = qubits
        self.bottleneck = bottleneck
        self.temporal = nn.Sequential(
            nn.Conv1d(input_shape[1], width, kernel_size=3, padding=1),
            nn.Tanh(), nn.AdaptiveAvgPool1d(2), nn.Dropout(dropout),
        )
        self.project = nn.Linear(2 * width, qubits)
        if bottleneck == "quantum":
            self.mapping = ReuploadingCircuit(qubits, blocks, entangle, reupload)
        elif bottleneck == "fourier":
            self.mapping = nn.Linear(2 * qubits, qubits)
        elif bottleneck in ("mlp", "matched_mlp"):
            self.mapping = nn.Sequential(nn.Linear(qubits, hidden), nn.Tanh(), nn.Linear(hidden, qubits))
        else:
            raise ValueError("Unknown bottleneck: " + bottleneck)

    def forward(self, windows):
        angles = math.pi * self.project(self.temporal(windows.transpose(1, 2)).reshape(len(windows), -1)).tanh()
        if self.bottleneck == "fourier":
            angles = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.mapping(angles)

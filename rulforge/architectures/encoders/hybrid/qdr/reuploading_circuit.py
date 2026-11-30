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

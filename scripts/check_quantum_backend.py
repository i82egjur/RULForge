"""Exercise actual batched sim, backward, optimizer and checkpoint loading."""
import io
from pathlib import Path
import sys

import torch
import torchquantum

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulforge.components.generic.encoders.hybrid.qdr import ReuploadingCircuit


def main():
    torch.manual_seed(9001)
    torch.set_num_threads(1)
    circuit = ReuploadingCircuit(4, 2)
    angles = torch.randn(5, 4, requires_grad=True)
    optimizer = torch.optim.Adam(circuit.parameters(), lr=.01)
    before = circuit(angles)
    assert before.shape == (5, 4) and torch.isfinite(before).all()
    before.square().mean().backward()
    for gradient in (angles.grad, circuit.rotations.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    optimizer.step()
    after = circuit(angles)
    assert not torch.allclose(before, after)
    stream = io.BytesIO()
    torch.save(circuit.state_dict(), stream)
    stream.seek(0)
    restored = ReuploadingCircuit(4, 2)
    restored.load_state_dict(torch.load(stream))
    assert torch.equal(after, restored(angles))
    print("CPU gate passed", torch.__version__, torchquantum.__version__,
          "input gradient", angles.grad.norm().item(), "circuit gradient", circuit.rotations.grad.norm().item())


if __name__ == "__main__":
    main()

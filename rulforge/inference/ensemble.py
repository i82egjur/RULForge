"""Predictive uncertainty from independent Gaussian regressors."""
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn


class DeepEnsemble(nn.Module):
    """Predict with independent Gaussian regressors stored on the CPU.

    Parameters
    ----------
    members : collection of torch.nn.Module
        Independently initialized conditional Gaussian models. Inference moves
        one member to the input device at a time.
    seeds : sequence of int
        Independent per-member initialization and training seeds.
    """
    def __init__(self, members, seeds):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.seeds = tuple(seeds)
        if not len(self.members) or len(self.members) != len(self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("DeepEnsemble requires one unique seed per member")
        parameters = [parameter for model in self.members for parameter in model.parameters()]
        if len({parameter.data_ptr() for parameter in parameters}) != len(parameters):
            raise ValueError("DeepEnsemble members must have independent parameter storage")

    def forward(self, x):
        """Return the individual conditional Gaussian forecasts for the batch."""
        return self.predict_conditionals(x)

    def predict_conditionals(self, x, draws=None, stochastic=True):
        """Return (members, batch, 1) tensors for location and scale."""
        outputs = []
        for member in self.members:
            device = next(member.parameters()).device
            try:
                member.to(x.device)
                outputs.append(member.predict_conditionals(x, stochastic=False))
            finally:
                member.to(device)
        return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs))

    def save_members(self, directory):
        """Save independently addressable torch state dictionaries for each member."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files = [directory / ("member_{:03d}.pt".format(i)) for i in range(len(self.members))]
        for path, member in zip(files, self.members):
            torch.save(member.state_dict(), str(path))
        return files

    def load_members(self, paths):
        """Load HNN member weights from standard trainer or member checkpoints."""
        paths = list(paths)
        if len(paths) != len(self.members) or len(set(map(str, paths))) != len(paths):
            raise ValueError("Provide one distinct checkpoint per ensemble member")
        states = []
        for path, member in zip(paths, self.members):
            state = torch.load(str(path), map_location="cpu")
            state = state["modules"]["model"] if "modules" in state else state
            deepcopy(member).load_state_dict(state)
            states.append(state)
        for state, member in zip(states, self.members):
            member.load_state_dict(state)

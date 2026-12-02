"""Predictive uncertainty from independent Gaussian regressors."""
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from rulforge.core.training.checkpoint import load_trusted_checkpoint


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
        parameters = [{parameter.storage().data_ptr() for parameter in model.parameters()} for model in self.members]
        if len({id(member) for member in self.members}) != len(self.members) or any(
                not parameters[index].isdisjoint(other)
                for index in range(len(parameters)) for other in parameters[:index]):
            raise ValueError("DeepEnsemble members must have independent parameter storage")

    def forward(self, x):
        """Return the individual conditional Gaussian forecasts for the batch.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels).

        Returns
        -------
        tuple of torch.Tensor
            Gaussian locations and positive standard deviations in matching tensors.
        """
        return self.predict_conditionals(x)

    def predict_conditionals(self, x, draws=None, stochastic=True):
        """Return (members, batch, 1) tensors for location and scale.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels).
        draws : int or None
            Compatibility argument. Prediction uses one conditional per member.
        stochastic : bool
            Compatibility argument. Member forecasts use deterministic conditional parameters.

        Returns
        -------
        tuple of torch.Tensor
            Location and scale of shape (members, batch, 1).
        """
        outputs = []
        for member in self.members:
            device = next(member.parameters()).device
            try:
                member.to(x.device)
                if hasattr(member, "predict_conditionals"):
                    outputs.append(member.predict_conditionals(x, stochastic=False))
                else:
                    loc, scale = member(x)
                    outputs.append((loc.unsqueeze(0), scale.unsqueeze(0)))
            finally:
                member.to(device)
        return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs))

    def save_members(self, directory):
        """Save independently addressable torch state dictionaries for each member.

        Parameters
        ----------
        directory : str or path-like
            Directory for per-member state dictionaries.

        Returns
        -------
        list
            Checkpoint paths ordered by member index.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files = [directory / ("member_{:03d}.pt".format(i)) for i in range(len(self.members))]
        for path, member in zip(files, self.members):
            torch.save(member.state_dict(), str(path))
        return files

    def load_members(self, paths):
        """Load HNN member weights from standard trainer or member checkpoints.

        Parameters
        ----------
        paths : sequence of path-like
            One distinct trusted checkpoint path per member, in member order.

        Returns
        -------
        None
            Parameters are restored in place after all checkpoints validate.
        """
        paths = list(paths)
        if len(paths) != len(self.members) or len(set(map(str, paths))) != len(paths):
            raise ValueError("Provide one distinct checkpoint per ensemble member")
        states = []
        for path, member in zip(paths, self.members):
            state = load_trusted_checkpoint(path, map_location="cpu")
            state = state["modules"]["model"] if "modules" in state else state
            deepcopy(member).load_state_dict(state)
            states.append(state)
        for state, member in zip(states, self.members):
            member.load_state_dict(state)

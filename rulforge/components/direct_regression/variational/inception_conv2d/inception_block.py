"""Parallel temporal convolution and pooling branches."""
from torch import nn

from rulforge.components.generic.encoders.convolutional.components.inception_branches import concatenate_branches


class _InceptionBlock(nn.Module):
    def __init__(self, channels, branches, activation, bias, dropout):
        super().__init__()
        modules = []
        for index, specification in enumerate(branches):
            layers = [nn.MaxPool1d(3, stride=1, padding=1)] if index == 3 else []
            width = channels
            for kernel, out in specification:
                layers.extend((nn.Conv1d(width, out, kernel, padding=kernel // 2, bias=bias),
                               activation()))
                width = out
            if dropout:
                layers.append(nn.Dropout(dropout / len(branches)))
            modules.append(nn.Sequential(*layers))
        self.branches = nn.ModuleList(modules)

    def forward(self, x):
        return concatenate_branches(x, self.branches)

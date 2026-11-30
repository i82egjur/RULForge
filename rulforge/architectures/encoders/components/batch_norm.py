import torch
from torch import nn


class CatalogBatchNorm(nn.Module):
    """Normalize axis 1 using Keras population moments and running statistics.

    Parameters
    ----------
    channels : int
        Width of the normalized channel axis. All other axes contribute to
        the batch moments, including singleton batches.
    """

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x):
        broadcast = (1, x.size(1)) + (1,) * (x.dim() - 2)
        if self.training:
            rows = x.transpose(0, 1).contiguous().view(x.size(1), -1)
            mean = rows.mean(dim=1)
            var = (rows - mean.unsqueeze(1)).pow(2).mean(dim=1)
            with torch.no_grad():
                self.running_mean.mul_(0.99).add_(0.01, mean)
                self.running_var.mul_(0.99).add_(0.01, var)
        else:
            mean, var = self.running_mean, self.running_var
        return ((x - mean.view(broadcast)) * (var + 0.001).rsqrt().view(broadcast)
                * self.weight.view(broadcast) + self.bias.view(broadcast))

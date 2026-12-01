"""Graph attention over the temporal or spatial view of a sensor window."""
import math

import torch
from torch import nn

from rulforge.components.generic.layers.gelu import GELU


class GraphViewAttention(nn.Module):
    """Mix learned attention with graph adjacency for one DVGTformer view."""

    def __init__(self, width, d_model, num_heads, lambda_param, d_ff, dropout, *, temporal):
        super().__init__()
        self.temporal = temporal
        self.d_model = d_model
        self.num_heads = num_heads
        self.lambda_param = lambda_param

        # Keep the historical names and initialization order for checkpoints.
        suffix = "temp" if temporal else "spat"
        for projection in ("Q", "K", "V"):
            setattr(self, f"linears_{projection}_{suffix}",
                    nn.ModuleList(nn.Linear(width, d_model) for _ in range(num_heads)))
        setattr(self, f"W_O_{suffix}", nn.Linear(d_model * num_heads, width))
        setattr(self, f"layer_norm1_{suffix}", nn.LayerNorm(width))
        setattr(self, f"layer_norm2_{suffix}", nn.LayerNorm(width))
        setattr(self, f"feed_forward_{suffix}", nn.Sequential(nn.Linear(width, d_ff), GELU(), nn.Linear(d_ff, width)))
        setattr(self, "dropout1" if temporal else "dropout2", nn.Dropout(dropout))

    def forward(self, x, adjacency):
        suffix = "temp" if self.temporal else "spat"
        query, key, value = (getattr(self, f"linears_{projection}_{suffix}") for projection in ("Q", "K", "V"))
        outputs = []
        for index in range(self.num_heads):
            q, k, v = query[index](x), key[index](x), value[index](x)
            scores = torch.bmm(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
            weights = ((1 - self.lambda_param) * torch.softmax(scores, dim=-1)
                       + self.lambda_param * torch.softmax(torch.relu(adjacency), dim=-1))
            outputs.append(torch.bmm(torch.softmax(weights, -1), v))
        output = getattr(self, f"W_O_{suffix}")(torch.cat(outputs, -1))
        attended = getattr(self, f"layer_norm1_{suffix}")(output) + x
        if self.temporal:
            attended = self.dropout1(attended)
        feed_forward = getattr(self, f"feed_forward_{suffix}")(attended)
        return getattr(self, f"layer_norm2_{suffix}")(feed_forward) + attended

"""Dense layer construction and tensor activations shared by neural components."""

import math
import torch
from torch import nn


class GELU(nn.Module):
    """Gaussian error linear unit activation."""
    def forward(self, x):
        """Apply the Gaussian error linear unit elementwise.

        Parameters
        ----------
        x : torch.Tensor
            Floating tensor of any shape.

        Returns
        -------
        torch.Tensor
            Activated tensor with the same shape as x.
        """
        return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))

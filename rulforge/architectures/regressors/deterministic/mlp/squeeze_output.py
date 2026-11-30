from torch import nn


class SqueezeOutput(nn.Module):
    """Remove a singleton prediction column."""
    def forward(self, x):
        """Remove the last axis if it has size one.

        Parameters
        ----------
        x : torch.Tensor
            Tensor with a final output axis.

        Returns
        -------
        torch.Tensor
            Tensor with a final singleton axis removed when present.
        """
        return x.squeeze(-1)

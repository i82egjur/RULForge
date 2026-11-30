import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadTemporalEncoder(nn.Module):
    """Aggregate temporal encodings from multiple heads.

    Parameters
    ----------
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    num_features : int
        Number of features represented per observation.
    """
    def __init__(self, num_heads, num_features):
        """See the class documentation for initialization parameters."""
        super(MultiHeadTemporalEncoder, self).__init__()
        self.num_heads = num_heads
        self.linears = nn.ModuleList([nn.Linear(num_features, 1) for _ in range(self.num_heads)])

    def forward(self, x):
        """Average the temporal encodings from all heads.

        Parameters
        ----------
        x : torch.Tensor
            Floating temporal features of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Mean temporal encoding with the same shape as x.
        """
        bs, _, L = x.size()
        outputs = []
        for i in range(self.num_heads):
            x_t = torch.transpose(x,-1,-2)
            temp = torch.sigmoid(self.linears[i](x_t)).view(bs, 1, L)
            temp = F.softmax(temp, dim=-1)
            output = temp * x
            outputs.append(output)
        outputs = torch.stack(outputs,0)
        return torch.mean(outputs,0)

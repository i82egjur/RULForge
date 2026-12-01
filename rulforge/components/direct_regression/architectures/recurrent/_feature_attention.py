import torch
from torch import nn


class SelfConcatAttentionForSeq(nn.Module):
    """Compute additive attention from concatenated keys and queries.

    Parameters
    ----------
    input_size : int
        Width of each input feature vector.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    """
    def __init__(self, input_size, attention_size):
        """See the class documentation for initialization parameters."""
        super(SelfConcatAttentionForSeq, self).__init__()
        self.attention = nn.Linear(input_size*2, attention_size)
        self.linear = nn.Linear(attention_size, 1, bias=False)
        self.attention_weights = 0
    def forward(self, key, query, values):  # (bs, 30, 14)
        """Pool values over time using attention on the concatenated key and query.

        Parameters
        ----------
        key : torch.Tensor
            Floating sequence of shape (batch, time, input_size), concatenated
            across the feature axis.
        query : torch.Tensor
            Floating sequence of shape (batch, time, input_size), concatenated
            across the feature axis.
        values : torch.Tensor
            Floating values of shape (batch, time, value_features).

        Returns
        -------
        tuple of torch.Tensor
            Pooled values (batch, 1, value_features) and attention weights (batch,
            time).
        """
        concat = torch.cat((key, query), dim=-1)  # (bs,30,28)
        scores = torch.tanh(self.attention(concat))  # (bs,30,20)
        scores = (self.linear(scores)).squeeze(-1)  # (bs,30)
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights.unsqueeze(1), values)
        self.attention_weights = attention_weights
        #self.sum_attention_weights += attention_weights
        return output, attention_weights

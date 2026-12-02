"""Additive attention for the recurrent sequence decoder."""

import torch
from torch import nn
from rulforge.components.generic.layers.multi_head_attention import apply_attention_layers


class AdditiveAttentionForSeq(nn.Module):
    """Pool recurrent outputs using a projected sequence or recurrent state
    query.

    Parameters
    ----------
    num_hidden : int
        Width of the hidden representation.
    attention_size : int
        Hidden width of the corresponding attention scorer.
    seq_len : int
        Number of time steps expected per sequence.
    query_source : {'state', 'sequence'}
        Choose whether the attention query comes from the recurrent state or
        the encoder sequence. Default is ``'state'``.
    """
    def __init__(self, num_hidden, attention_size, seq_len, query_source="state"):
        """See the class documentation for initialization parameters."""
        super(AdditiveAttentionForSeq, self).__init__()
        self.attention = nn.Linear(attention_size, 1)
        self.linear1 = nn.Linear(num_hidden, attention_size, bias=False)
        self.linear2 = nn.Linear(num_hidden, attention_size, bias=False)
        self.seq_len = seq_len
        self.query_source = query_source
        self.attention_weight = 0


    def forward(self, encoder_output, encoder_state):
        """Pool encoder time steps with the projected query and return attention
        weights.

        Parameters
        ----------
        encoder_output : torch.Tensor
            Encoder outputs of shape (batch, time, hidden).
        encoder_state : torch.Tensor
            Encoder hidden state of shape (layers, batch, hidden). Ignored for
            sequence queries.

        Returns
        -------
        tuple of torch.Tensor
            Pooled context (batch, 1, hidden) and attention weights (batch, time).
        """
        if self.query_source == "sequence":
            average_state = encoder_output.mean(dim=1, keepdim=True)
        else:
            average_state = encoder_state.mean(dim=0).unsqueeze(1)
        average_state = average_state.repeat(1, self.seq_len, 1)  # (bs,30,n_h)
        average_state = self.linear1(average_state)  # (bs,30,a_s)
        keys = self.linear2(encoder_output)  # (bs,30,a_s)
        added = average_state + keys  # (bs,30,a_s)
        scores = torch.tanh(added)  # (bs,30,a_s)
        scores = (self.attention(scores)).squeeze(-1)  # (bs,30)
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights.unsqueeze(1), encoder_output)
        self.attention_weight = attention_weights
        return output, attention_weights

    apply_attention_layers = staticmethod(apply_attention_layers)

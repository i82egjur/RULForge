import torch
from torch import nn
from torch.nn import functional as F
from rulforge.components.generic.layers.initialization import LayerInitialization


class CatalogLSTM(nn.Module):
    """Run a Keras-layout LSTM with a single bias vector per direction.

    Parameters
    ----------
    input_size : int
        Width of the final axis of (batch, time, features).
    hidden_size : int
        Number of units per direction.
    return_sequences : bool, optional
        Return (batch, time, width) when true, or (batch, width) otherwise.
    recurrent_dropout : float, optional
        Drop probability for hidden-state inputs. Each gate gets its own
        per-example mask, held fixed across time for one training forward.
    reverse : bool, optional
        Process the sequence from its last step and realign sequence output.
    """

    def __init__(self, input_size, hidden_size, return_sequences=False,
                 recurrent_dropout=0., reverse=False):
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("LSTM widths must be positive integers")
        if not 0. <= recurrent_dropout < 1.:
            raise ValueError("recurrent_dropout must be in [0, 1)")
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences
        self.recurrent_dropout = recurrent_dropout
        self.reverse = reverse
        self.input_projection = LayerInitialization.glorot(nn.Linear(input_size, 4 * hidden_size))
        self.recurrent_projection = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        nn.init.orthogonal_(self.recurrent_projection.weight)
        with torch.no_grad():
            self.input_projection.bias[hidden_size:2 * hidden_size].fill_(1.)

    def forward(self, inputs):
        projected = self.input_projection(inputs)
        if self.reverse:
            projected = projected.flip((1,))
        hidden = cell = projected.new_zeros((inputs.size(0), self.hidden_size))
        masks = None
        if self.training and self.recurrent_dropout:
            masks = [F.dropout(torch.ones_like(hidden), p=self.recurrent_dropout, training=True)
                     for _ in range(4)]
            weights = self.recurrent_projection.weight.chunk(4, dim=0)
        outputs = []
        for step in projected.unbind(dim=1):
            if masks is None:
                i, f, g, o = (step + self.recurrent_projection(hidden)).chunk(4, dim=-1)
            else:
                i, f, g, o = (term + F.linear(hidden * mask, weight)
                              for term, mask, weight in zip(step.chunk(4, dim=-1), masks, weights))
            cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
            hidden = o.sigmoid() * cell.tanh()
            if self.return_sequences:
                outputs.append(hidden)
        if not self.return_sequences:
            return hidden
        sequence = torch.stack(outputs, dim=1)
        return sequence.flip((1,)) if self.reverse else sequence

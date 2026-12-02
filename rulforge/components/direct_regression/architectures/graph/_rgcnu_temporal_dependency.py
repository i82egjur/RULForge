import torch.nn as nn


class TDL(nn.Module):
    """Encode temporal dependencies with a recurrent layer.

    Parameters
    ----------
    num_nodes : int
        Number of sensor nodes in each input graph.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer.
    """
    def __init__(self, num_nodes, encoder_hidden_dim):
        """See the class documentation for initialization parameters."""
        super(TDL, self).__init__()
        self.lstm = nn.LSTM(num_nodes, encoder_hidden_dim, batch_first=True)

    def forward(self, X):
        """Encode the sequence with the temporal recurrent layer.

        Parameters
        ----------
        X : torch.Tensor
            Floating spatial features of shape (batch, nodes, time).

        Returns
        -------
        torch.Tensor
            Temporal hidden states of shape (batch, time, encoder_hidden_dim).
        """
        X, _ = self.lstm(X.permute(0, 2, 1))  # (bs, f, L)
        return X

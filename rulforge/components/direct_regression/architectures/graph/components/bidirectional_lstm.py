import torch
from torch import nn
from torch.nn import functional as F


class Bi_LSTM_Standard(nn.Module):
    """Run a bidirectional LSTM over per-node temporal features.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    num_hidden : int
        Width of the hidden representation.
    time_length : int
        Number of time steps expected per sequence.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    """
    def __init__(self,  input_dim, num_hidden,time_length, dropout=0.2):
        """Initialize the Bi LSTM Standard component.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        num_hidden : int
            Width of the hidden representation.
        time_length : int
            Number of time steps expected per sequence.
        dropout : float
            Drop probability in [0, 1] for the corresponding layer during training.
            Default is ``0.2``.
        """
        super(Bi_LSTM_Standard, self).__init__()
        # num_hidden = 64
        self.input_dim = input_dim

        self.time_length = time_length
        self.bi_lstm1 = nn.LSTM(input_size=self.input_dim,
                                hidden_size=num_hidden,
                                num_layers=1,
                                batch_first=True,
                                dropout=0,
                                bidirectional=True)
        self.drop1 = nn.Dropout(p=dropout)

        self.bi_lstm2 = nn.LSTM(input_size=num_hidden,
                                hidden_size=num_hidden*2,
                                num_layers=1,
                                batch_first=True,
                                dropout=0,
                                bidirectional=True)
        self.drop2 = nn.Dropout(p=dropout)

        self.bi_lstm3 = nn.LSTM(input_size=num_hidden*2,
                                hidden_size=num_hidden,
                                num_layers=1,
                                batch_first=True,
                                bidirectional=True)

        self.drop3 = nn.Dropout(p=dropout)


    def forward(self, x):
        ### size of x is (time_length, Bs, dimension)
        """Encode a temporal sequence with the bidirectional recurrent layer.

        Parameters
        ----------
        x : torch.Tensor
            Floating input of shape (batch_axis, sequence_axis, input_dim), as
            interpreted by the batch-first Torch LSTMs.

        Returns
        -------
        torch.Tensor
            Features with the original first two axes and a final width of
            num_hidden.
        """
        x, _ = self.bi_lstm1(x)
        x_split = torch.split(x, (x.shape[2] // 2), 2)
        x = x_split[0] + x_split[1]
        x, _ = self.bi_lstm2(x)
        x_split = torch.split(x, (x.shape[2] // 2), 2)
        x = x_split[0] + x_split[1]
        x = self.drop2(x)

        x2, _ = self.bi_lstm3(x)
        # x2_presp = torch.split(x2, 1, 1)
        x2_presp = x2

        x2_split = torch.split(x2_presp, (x2_presp.shape[2] // 2), 2)
        x2 = x2_split[0] + x2_split[1]
        x2 = self.drop3(x2)


        return F.leaky_relu(x2)

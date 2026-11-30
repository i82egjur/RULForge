import torch.nn as nn
import torch
import math


class Gating(nn.Module):
    """Weight and combine embedded transformer streams.

    Parameters
    ----------
    m : int
        Feature width of the last axis of the input signal.
    d_model : int
        Width of the embedding.
    seq_len : int
        Number of time steps expected per sequence.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``3``.
    """
    def __init__(self, m,d_model, seq_len, kernel_size=3): # 128,128
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.m = m
        self.seq_len = seq_len
        # the reset gate r_i
        self.W_r = nn.Parameter(torch.Tensor(m, m))
        self.V_r = nn.Parameter(torch.Tensor(m, m))
        self.b_r = nn.Parameter(torch.Tensor(m))

        # the update gate u_i
        self.W_u = nn.Parameter(torch.Tensor(m, m))
        self.V_u = nn.Parameter(torch.Tensor(m, m))
        self.b_u = nn.Parameter(torch.Tensor(m))

        # the output
        self.W_e = nn.Parameter(torch.Tensor(m, d_model))
        self.b_e = nn.Parameter(torch.Tensor(d_model))

        self.init_weights()

        self.cnn_layers = nn.Sequential(
            nn.Conv1d(seq_len,seq_len, kernel_size=kernel_size, stride=1, padding=kernel_size // 2),
        )


    def init_weights(self):
        """Initialize the learnable weights."""
        stdv = 1.0 / math.sqrt(self.m)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, x):

        """Compute a weighted combination of embedded transformer streams.

        Parameters
        ----------
        x : torch.Tensor
            Floating signal of shape (batch, seq_len, m). The convolution slides
            along the final axis and treats sequence positions as its input
            channels.

        Returns
        -------
        torch.Tensor
            Gated embeddings of shape (batch, seq_len, d_model).
        """
        x = x
        x_i = x #only applying the gating on the current row even with the stack of 3 rows cames as input (1,1,30,14)
        h_i = self.cnn_layers(x) # shape becomes 1,1,1,14 as the nn.conv2d has output channel as 1 but the convolution is applied on whole past input (stack of three)
        r_i = torch.sigmoid(torch.matmul(h_i, self.W_r) + torch.matmul(x_i, self.V_r) + self.b_r)
        u_i = torch.sigmoid(torch.matmul(h_i, self.W_u) + torch.matmul(x_i, self.V_u) + self.b_u)
        # the output of the gating mechanism
        hh_i = torch.mul(h_i, u_i) + torch.mul(x_i, r_i)

        return torch.matmul(hh_i, self.W_e) + self.b_e # (the final output is 1,1,1,128 as the encoder has size of 128.)

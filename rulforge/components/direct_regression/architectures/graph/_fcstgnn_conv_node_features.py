import torch
from torch import nn


class Feature_extractor_1DCNN_RUL(nn.Module):
    """Encode time patches for connected spatial-temporal graph propagation.

    Parameters
    ----------
    input_channels : int
        Number of input channels.
    num_hidden : int
        Width of the hidden representation.
    out_dim : int
        Number of output features.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``8``.
    stride : int or sequence of int
        Step between successive windows or kernel positions. Default is ``1``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0``.
    """
    def __init__(self, input_channels, num_hidden, out_dim, kernel_size = 8, stride = 1, dropout = 0):
        """Initialize the Feature extractor 1DCNN RUL component.

        Parameters
        ----------
        input_channels : int
            Number of input channels.
        num_hidden : int
            Width of the hidden representation.
        out_dim : int
            Number of output features.
        kernel_size : int
            Width of the temporal kernel in samples at the layer input. Default is
            ``8``.
        stride : int or sequence of int
            Step between successive windows or kernel positions. Default is ``1``.
        dropout : float
            Drop probability in [0, 1] for the corresponding layer during training.
            Default is ``0``.
        """
        super(Feature_extractor_1DCNN_RUL, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(num_hidden, out_dim, kernel_size=kernel_size, stride=1, bias=False, padding=1),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )


    def forward(self, x_in):
        ### input dim is (bs, tlen, feature_dim)
        """Encode each time patch with the convolutional feature extractor.

        Parameters
        ----------
        x_in : torch.Tensor
            Floating input patches of shape (patches, time, channels).

        Returns
        -------
        torch.Tensor
            Encoded patches in channel-first order (patches, out_dim,
            encoded_time).
        """
        x = torch.transpose(x_in, -1,-2)

        x = self.conv_block1(x)
        x = self.conv_block2(x)

        return x

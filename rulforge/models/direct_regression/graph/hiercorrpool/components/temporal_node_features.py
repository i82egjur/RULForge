from torch import nn


class Feature_extractor_1DCNN(nn.Module):
    """Encode sensor patches with the pooling model's convolutional stack.

    Parameters
    ----------
    input_channels : int
        Number of input channels.
    num_hidden : int
        Width of the hidden representation.
    output_dimension : int
        Number of output features.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    stride : int or sequence of int
        Step between successive windows or kernel positions.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    """
    def __init__(self, input_channels, num_hidden, output_dimension, kernel_size, stride, dropout):
        """Initialize the Feature extractor 1DCNN component.

        Parameters
        ----------
        input_channels : int
            Number of input channels.
        num_hidden : int
            Width of the hidden representation.
        output_dimension : int
            Number of output features.
        kernel_size : int
            Width of the temporal kernel in samples at the layer input.
        stride : int or sequence of int
            Step between successive windows or kernel positions.
        dropout : float
            Drop probability in [0, 1] for the corresponding layer during training.
        """
        super(Feature_extractor_1DCNN, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(num_hidden, num_hidden*2, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(num_hidden*2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(num_hidden*2, num_hidden*4, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(num_hidden*4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )


    def forward(self, x_in):
        """Encode channels with grouped temporal convolutions.

        Parameters
        ----------
        x_in : torch.Tensor
            Channel-first input of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Encoded sequence in channel-first layout.
        """
        x = self.conv_block1(x_in)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return x

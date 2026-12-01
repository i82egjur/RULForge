from torch import nn
from torch.nn.utils import weight_norm
from rulforge.components.direct_regression.architectures.graph.components.chomp_1d import Chomp1d


class TemporalConvNet(nn.Module):
    """Stack causal dilated temporal convolutions.

    Parameters
    ----------
    num_inputs : int
        Number of temporal convolution input channels.
    num_channels : sequence of int
        Two channel widths. The second width gives the active convolution
        output channels.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    """
    def __init__(self, num_inputs, num_channels, kernel_size):
        """See the class documentation for initialization parameters."""
        super(TemporalConvNet, self).__init__()

        in_channels0 = num_inputs
        out_channels0 = num_channels[1]
        stride = 1
        dilation0 = 1
        padding0 = (kernel_size - 1) * dilation0

        # These layers are registered by the published model even though the forward
        # uses conv_block1 and conv_block2. Keep initialization order and checkpoint keys.
        self.net0 = nn.Sequential(
            weight_norm(nn.Conv1d(in_channels0, out_channels0, kernel_size, stride=stride, padding=padding0,
                                  dilation=dilation0)),
            nn.ReLU(),
            weight_norm(nn.Conv1d(out_channels0, out_channels0, kernel_size, stride=stride, padding=padding0,
                                  dilation=dilation0)),
            nn.ReLU(),
        )

        self.downsample0 = nn.Conv1d(in_channels0, out_channels0, 1) if in_channels0 != out_channels0 else None
        self.relu = nn.ReLU()

        in_channels1 = num_channels[0]
        out_channels1 = num_channels[1]
        dilation1 = 2
        padding1 = (kernel_size - 1) * dilation1
        self.net1 = nn.Sequential(
            nn.Conv1d(in_channels0, out_channels1, kernel_size, stride=stride, padding=padding1, dilation=dilation1),
            nn.ReLU(),
            nn.Conv1d(out_channels1, out_channels1, kernel_size, stride=stride, padding=padding1, dilation=dilation1),
            nn.ReLU(),
        )
        self.downsample1 = nn.Conv1d(out_channels1, out_channels1, 1) if in_channels1 != out_channels1 else None

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels0, out_channels0, kernel_size=kernel_size, stride=stride, bias=False, padding=padding0,
                      dilation=dilation0),
            Chomp1d(padding0),
            nn.BatchNorm1d(out_channels0),
            nn.ReLU(),
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(out_channels0, out_channels1, kernel_size=kernel_size, stride=stride, bias=False,
                      padding=padding1, dilation=dilation1),
            Chomp1d(padding1),
            nn.BatchNorm1d(out_channels1),
            nn.ReLU(),
        )

    def forward(self, inputs):
        """Apply the temporal convolution stack in channel-first layout.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating channel-first sequences of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Convolution output of shape (batch, final_channels, time).
        """
        x0 = self.conv_block1(inputs)
        res0 = inputs if self.downsample0 is None else self.downsample0(inputs)
        out_0 = self.relu(x0 + res0)

        x1 = self.conv_block2(out_0)
        res1 = out_0 if self.downsample1 is None else self.downsample1(out_0)
        return self.relu(x1 + res1)[:, :, :]

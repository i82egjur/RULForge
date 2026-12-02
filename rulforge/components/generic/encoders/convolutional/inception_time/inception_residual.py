from torch import nn
from rulforge.components.generic.layers.batch_norm import CatalogBatchNorm
from rulforge.components.generic.layers.same_conv_1d import SameConv1d


class _InceptionResidual(nn.Module):
    def __init__(self, modules, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(*modules)
        self.shortcut = nn.Sequential(SameConv1d(in_channels, out_channels, 1, bias=False),
                                      CatalogBatchNorm(out_channels))

    def forward(self, x):
        return (self.main(x) + self.shortcut(x)).relu()

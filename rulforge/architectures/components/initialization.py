"""PyTorch 1.0.1 primitives for the CeRULEo Keras catalog ports.

Adapted operations follow the CeRULEo source and Keras layer contracts.
See third_party/licenses/CeRULEo-MIT.txt for the upstream notice.
"""

from torch import nn


class LayerInitialization:
    @staticmethod
    def glorot(module):
        """Initialize a convolution or affine layer with Glorot uniform and zero bias."""
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        return module

    @staticmethod
    def normalized_relu(convolution):
        """Return convolution, catalog batch normalization and ReLU in execution order."""
        from rulforge.architectures.encoders.components.batch_norm import CatalogBatchNorm

        return convolution, CatalogBatchNorm(convolution.out_channels), nn.ReLU()


glorot = LayerInitialization.glorot
normalized_relu = LayerInitialization.normalized_relu

"""Fixed-window Inception encoder."""
from torch import nn

from rulforge.components.generic.projectors.flatten import Flatten
from rulforge.components.generic.layers.feature_sequential import FeatureSequential
from rulforge.components.direct_regression.variational.inception_conv2d.inception_block import _InceptionBlock
from rulforge.components.generic.encoders.convolutional.components.window_encoder import _WindowEncoder


class DeVolInceptionEncoder(_WindowEncoder):
    """Embed windows using the DeVol-style BayesRUL Inception.

    Parameters
    ----------
    input_shape : tuple of int
        Positive time length and sensor count.
    activation : str, optional
        Activation on each convolution and the dense projection.
    dropout : float, optional
        Dense dropout after activation. Convolutional branch outputs use a
        quarter of this probability.
    bias : bool, optional
        Include biases in the convolutions. The dense projection uses bias.
    require_18_sensors : bool, optional
        Enforce the historical benchmark's sensor count. By default the first
        block uses the sensor count from ``input_shape``.

    Notes
    -----
    Each branch applies one-dimensional convolutions across time. The
    ``devol_inception`` accepts arbitrary positive sensor counts.
    The ``devol_inception_18`` benchmark configuration requires 18 sensors.

    References
    ----------
    DeVol, Saldana and Fu (2021). https://doi.org/10.36001/phmconf.2021.v13i1.3109
    Basora et al. (2024). https://doi.org/10.1016/j.ress.2024.110513
    """
    _convolution_layout = "channel_first"

    def __init__(self, input_shape, activation="relu", dropout=0., bias=True, require_18_sensors=False):
        super().__init__(input_shape, activation, dropout, bias)
        time, sensors = self.input_shape
        if require_18_sensors and sensors != 18:
            raise ValueError("BayesRUL Inception benchmark requires exactly 18 input features")
        self.output_size = 64
        self.layers = FeatureSequential(
            _InceptionBlock(sensors, (((1, 27),), ((3, 27),), ((5, 27),), ((3, 27),)),
                            self.activation, bias, dropout),
            _InceptionBlock(108, (((1, 16),), ((1, 64), (3, 16)),
                                  ((1, 64), (5, 16)), ((1, 32),)),
                            self.activation, bias, dropout),
            Flatten(), nn.Linear(80 * time, self.output_size), self.activation(),
            *([nn.Dropout(dropout)] if dropout else []),
            feature_end=2, feature_kind="channel_first_sequence", feature_size=80,
        )


# Preserve old import paths and pickled class references.
Inception = DeVolInceptionEncoder

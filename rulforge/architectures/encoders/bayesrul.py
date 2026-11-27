"""Window encoders specified by the BayesRUL benchmark and its reference."""
from torch import cat, nn

from ..components.convolution import Flatten


_ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh,
                "leaky_relu": nn.LeakyReLU}


def _hidden(layer, activation, dropout=0):
    return [layer, *([nn.Dropout(dropout)] if dropout else []), activation()]


class _WindowEncoder(nn.Module):
    def __init__(self, input_shape, activation, dropout, bias):
        super().__init__()
        self.input_shape = tuple(input_shape)
        if len(self.input_shape) != 2 or any(type(n) is not int or n < 1 for n in self.input_shape):
            raise ValueError("BayesRUL input_shape must contain positive time and sensor dimensions")
        if activation not in _ACTIVATIONS or not 0 <= dropout < 1 or type(bias) is not bool:
            raise ValueError("Invalid BayesRUL activation, dropout or bias")
        self.activation = _ACTIVATIONS[activation]

    def _validate(self, x):
        if x.dim() != 3 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError("Expected windows shaped (batch, {}, {})".format(*self.input_shape))


class Linear(_WindowEncoder):
    """Flatten (batch, time, sensors) and embed with 256, 128, 128 and 32 units.

    Parameters
    ----------
    input_shape : tuple of int
        Window length and sensor count, both positive.
    activation : str, optional
        Hidden activation, one of relu, sigmoid, tanh and leaky_relu.
    dropout : float, optional
        Elementwise drop probability between affine and activation operations.
    bias : bool, optional
        Include biases in the four hidden transformations.
    """
    def __init__(self, input_shape, activation="relu", dropout=0., bias=True):
        super().__init__(input_shape, activation, dropout, bias)
        time, sensors = self.input_shape
        layers = [Flatten()]
        widths = (time * sensors, 256, 128, 128, 32)
        for left, right in zip(widths, widths[1:]):
            layers.extend(_hidden(nn.Linear(left, right, bias=bias), self.activation, dropout))
        self.layers = nn.Sequential(*layers)
        self.output_size = widths[-1]

    def forward(self, x):
        """Return a (batch, 32) representation."""
        self._validate(x)
        return self.layers(x)


class Conv(_WindowEncoder):
    """Embed (batch, time, sensors) windows with valid 2-D convolutions.

    Parameters
    ----------
    input_shape : tuple of int
        At least 11 time steps and 18 sensors.
    activation : str, optional
        Hidden activation.
    dropout : float, optional
        Elementwise drop probability before each activation.
    bias : bool, optional
        Include convolutional biases.

    Notes
    -----
    The 16, 32 and 64 channel stages use kernels (5, 9), (2, 10) and
    (2, 1). The last two stages end in (2, 1) average pooling.
    """
    def __init__(self, input_shape, activation="relu", dropout=0., bias=True):
        super().__init__(input_shape, activation, dropout, bias)
        time, sensors = self.input_shape
        if time < 11 or sensors < 18:
            raise ValueError("BayesRUL Conv requires time >= 11 and sensors >= 18")
        act = self.activation
        self.layers = nn.Sequential(
            *_hidden(nn.Conv2d(1, 16, (5, 9), bias=bias), act, dropout),
            *_hidden(nn.Conv2d(16, 32, (2, 10), bias=bias), act, dropout),
            nn.AvgPool2d((2, 1)),
            *_hidden(nn.Conv2d(32, 64, (2, 1), bias=bias), act, dropout),
            nn.AvgPool2d((2, 1)), Flatten())
        self.output_size = 64 * (((time - 5) // 2 - 1) // 2) * (sensors - 17)

    def forward(self, x):
        """Return flattened convolutional activations with the batch axis first."""
        self._validate(x)
        return self.layers(x.unsqueeze(1))


class Conv2(_WindowEncoder):
    """Embed windows with the reference's two Conv2 topologies.

    Parameters
    ----------
    input_shape : tuple of int
        At least four time steps and sensors when dropout is zero, eight
        when it is positive.
    activation : str, optional
        Hidden activation.
    dropout : float, optional
        A positive value selects valid kernel-four convolutions with one
        pooling operation and a 128-unit embedding. Zero uses SAME
        kernel-five convolutions, two pools and a 1024-unit embedding.
    bias : bool, optional
        Must be True. The reference always uses biases in Conv2.
    """
    def __init__(self, input_shape, activation="relu", dropout=0., bias=True):
        super().__init__(input_shape, activation, dropout, bias)
        if not bias:
            raise ValueError("BayesRUL Conv2 uses biases in every affine operation")
        time, sensors = self.input_shape
        minimum = 8 if dropout else 4
        if min(time, sensors) < minimum:
            raise ValueError("BayesRUL Conv2 requires time and sensors >= {}".format(minimum))
        act, pool = self.activation, nn.MaxPool2d(2)
        if dropout:
            layers = [*_hidden(nn.Conv2d(1, 32, 4), act, dropout),
                      *_hidden(nn.Conv2d(32, 32, 4), act, dropout), pool]
            flattened = 32 * ((time - 6) // 2) * ((sensors - 6) // 2)
            self.output_size = 128
        else:
            layers = [nn.Conv2d(1, 32, 5, padding=2), act(), pool,
                      nn.Conv2d(32, 32, 5, padding=2), act(), nn.MaxPool2d(2)]
            flattened = 32 * (time // 4) * (sensors // 4)
            self.output_size = 1024
        self.layers = nn.Sequential(*layers, Flatten(),
                                    *_hidden(nn.Linear(flattened, self.output_size), act, dropout))

    def forward(self, x):
        """Return a (batch, 128) or (batch, 1024) representation."""
        self._validate(x)
        return self.layers(x.unsqueeze(1))


class _InceptionBlock(nn.Module):
    def __init__(self, channels, branches, activation, bias, dropout):
        super().__init__()
        modules = []
        for index, specification in enumerate(branches):
            layers = [nn.MaxPool1d(3, stride=1, padding=1)] if index == 3 else []
            width = channels
            for kernel, out in specification:
                layers.extend((nn.Conv1d(width, out, kernel, padding=kernel // 2, bias=bias),
                               activation()))
                width = out
            if dropout:
                layers.append(nn.Dropout(dropout / len(branches)))
            modules.append(nn.Sequential(*layers))
        self.branches = nn.ModuleList(modules)

    def forward(self, x):
        return cat([branch(x) for branch in self.branches], dim=1)


class Inception(_WindowEncoder):
    """Embed windows using the DeVol-style BayesRUL Inception.

    Parameters
    ----------
    input_shape : tuple of int
        Positive time length and exactly 18 sensors in the benchmark.
    activation : str, optional
        Activation on each convolution and the dense projection.
    dropout : float, optional
        Dense dropout after activation. Convolutional branch outputs use a
        quarter of this probability.
    bias : bool, optional
        Include biases in the convolutions. The dense projection uses bias.
    require_18_sensors : bool, optional
        Enforce benchmark sensor geometry. False explicitly adapts the first
        block's input channels to the supplied dataset.

    References
    ----------
    DeVol, Saldana and Fu (2021). https://doi.org/10.36001/phmconf.2021.v13i1.3109
    Basora et al. (2024). https://doi.org/10.1016/j.ress.2024.110513
    """
    def __init__(self, input_shape, activation="relu", dropout=0., bias=True, require_18_sensors=True):
        super().__init__(input_shape, activation, dropout, bias)
        time, sensors = self.input_shape
        if require_18_sensors and sensors != 18:
            raise ValueError("BayesRUL Inception benchmark requires exactly 18 input features")
        self.output_size = 64
        self.layers = nn.Sequential(
            _InceptionBlock(sensors, (((1, 27),), ((3, 27),), ((5, 27),), ((3, 27),)),
                            self.activation, bias, dropout),
            _InceptionBlock(108, (((1, 16),), ((1, 64), (3, 16)),
                                  ((1, 64), (5, 16)), ((1, 32),)),
                            self.activation, bias, dropout),
            Flatten(), nn.Linear(80 * time, self.output_size), self.activation(),
            *([nn.Dropout(dropout)] if dropout else []))

    def forward(self, x):
        """Return a (batch, 64) representation."""
        self._validate(x)
        return self.layers(x.transpose(1, 2))

from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from rulforge.components.generic.layers.initialization import glorot
from rulforge.components.generic.projectors.base import BaseProjector


class GaussianProjection(BaseProjector):
    """Map final-axis features to diagonal Gaussian or diffusion parameters.

    Set `input_kind="sequence"` for time-distributed log variance. A vector
    can produce raw log variance, clamped/exponentiated log scale with a
    positive floor, or softplus diffusion coefficients. Sampling is separate.

    Parameters
    ----------
    input_dim, output_dim : int
        Input feature width and number of Gaussian or diffusion coordinates.
    parameter : {'logvar', 'scale', 'diffusion'}, optional
        Dispersion parameterization. Log variance is an unconstrained value.
    input_kind : {'vector', 'sequence'}, optional
        A sequence of shape (batch, time, features) permits log variance.
        Vectors of shape (batch, features) support all parameterizations.
    bias : bool, optional
        Include bias in the affine maps.
    min_sigma : float, optional
        Additive scale floor in the scale parameterization.
    spectral : bool, optional
        Apply a spectrally normalized affine map before the two output maps.
    glorot_init : bool, optional
        Use Glorot initialization for the location and dispersion maps.
    """

    def __init__(self, input_dim, output_dim, parameter="logvar", *, input_kind="vector",
                 bias=True, min_sigma=1e-4, spectral=False, glorot_init=False):
        super().__init__()
        kinds = {
            ("vector", "logvar"): "logvar_vector",
            ("sequence", "logvar"): "logvar_sequence",
            ("vector", "scale"): "normal",
            ("vector", "diffusion"): "diffusion",
        }
        if (input_kind, parameter) not in kinds:
            raise ValueError("Unsupported Gaussian input kind and dispersion parameter")
        self.input_kind = input_kind
        self.output_kind = kinds[input_kind, parameter]
        self.input_size = input_dim
        self.output_size = output_dim
        self.parameter = parameter
        self.min_sigma = min_sigma
        self.pre_projection = spectral_norm(nn.Linear(input_dim, input_dim, bias=bias)) if spectral else None
        self.location = nn.Linear(input_dim, output_dim, bias=bias)
        self.dispersion = nn.Linear(input_dim, output_dim, bias=bias)
        if glorot_init:
            glorot(self.location)
            glorot(self.dispersion)

    def forward(self, x):
        """Return location and dispersion, preserving all leading dimensions.

        Parameters
        ----------
        x : torch.Tensor
            Vector or sequence with input_dim features on the last axis.

        Returns
        -------
        tuple of torch.Tensor
            Location and dispersion tensors, each with the input's leading dimensions and output_dim features.
        """
        if self.pre_projection is not None:
            x = self.pre_projection(x)
        location, raw = self.location(x), self.dispersion(x)
        if self.parameter == "diffusion":
            raw = F.softplus(raw)
        elif self.parameter == "scale":
            raw = raw.clamp(min=-10., max=5.).exp() + self.min_sigma
        return location, raw

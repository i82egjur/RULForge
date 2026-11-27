"""Native variational affine operators for Gaussian and radial weight posteriors."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from rulforge.losses.variational import gaussian_kl, radial_gaussian_kl


class WeightPosterior(nn.Module):
    """One mean-field Gaussian or tensor-wise radial posterior event.

    Parameters
    ----------
    location : torch.Tensor
        Initial mean, with the shape of one weight or bias tensor.
    initial_scale : float
        Initial positive coordinate scale. Softplus of the learned
        unconstrained rho recovers the scale.
    radial : bool, optional
        Draw a scalar standard normal radius and a uniform direction over
        the event. Marginal variance is scale squared divided by event size.

    References
    ----------
    Farquhar, Osborne and Gal (2020). https://arxiv.org/abs/1907.00865
    """
    def __init__(self, location, initial_scale, radial=False):
        super().__init__()
        if not 0 < initial_scale < float("inf"):
            raise ValueError("Initial posterior scale must be positive and finite")
        self.location = nn.Parameter(location.detach().clone())
        rho = initial_scale + math.log(-math.expm1(-initial_scale))
        self.rho = nn.Parameter(torch.full_like(location, rho))
        self.radial = radial

    @property
    def scale(self):
        """Return the positive coordinate scale."""
        return F.softplus(self.rho).clamp_min(1e-20)

    @property
    def variance(self):
        """Return the marginal variance of each weight coordinate."""
        return self.scale.pow(2) / (self.location.numel() if self.radial else 1)

    def rsample(self, samples=None):
        """Draw a differentiable event or independently draw a leading sample axis."""
        if samples is not None and (type(samples) is not int or samples < 1):
            raise ValueError("Posterior sample count must be a positive integer")
        shape = self.location.shape if samples is None else (samples,) + tuple(self.location.shape)
        noise = self.location.new_empty(shape).normal_()
        if self.radial:
            rows = noise.reshape(-1, self.location.numel())
            radius = rows.new_empty((rows.size(0), 1)).normal_()
            noise = (rows / rows.norm(2, dim=1, keepdim=True).clamp_min(1e-20) * radius).view(shape)
        return self.location + self.scale * noise

    def kl(self, prior_loc, prior_scale, radial_estimator="analytic"):
        """Calculate the event KL to an independent Gaussian prior."""
        if not self.radial:
            return gaussian_kl(self.location, self.scale, prior_loc, prior_scale).sum()
        if radial_estimator not in ("analytic", "monte_carlo"):
            raise ValueError("Unknown radial KL estimator " + radial_estimator)
        draw = self.rsample() if radial_estimator == "monte_carlo" else None
        return radial_gaussian_kl(self.location, self.scale, prior_loc, prior_scale, draw)


_OPERATORS = {nn.Linear: F.linear, nn.Conv1d: F.conv1d, nn.Conv2d: F.conv2d}


class VariationalAffine(nn.Module):
    """Apply a variational linear, 1-D or 2-D convolutional transformation.

    Parameters
    ----------
    layer : torch.nn.Module
        Exact torch.nn.Linear, Conv1d or Conv2d configured for zero padding.
    method : {'lrt', 'fo', 'rad'}
        Training perturbation estimator.
    initial_scale : float
        Positive initial posterior coordinate scale.
    prior_loc, prior_scale : float
        Location and positive standard deviation of the scalar Gaussian prior.
    from_weights : bool, optional
        Use supplied affine weights and biases as initial posterior locations.
        False initializes to the prior location.

    Notes
    -----
    Local reparameterization uses exact marginal activation moments. Its
    independent noise at convolutional positions drops the spatial covariance
    induced by shared kernels. Flipout shares one centered weight perturbation
    and multiplies it by independent input and output signs per example,
    constant across spatial positions. Bias noise is sampled independently per
    example and shared across its spatial positions. Weight-space prediction
    retains spatial covariance.

    References
    ----------
    Kingma, Salimans and Welling (2015). https://arxiv.org/abs/1506.02557
    Wen et al. (2018). https://arxiv.org/abs/1803.04386
    """
    def __init__(self, layer, method, initial_scale, prior_loc=0., prior_scale=1., from_weights=True):
        super().__init__()
        kind = type(layer)
        if kind not in _OPERATORS or getattr(layer, "padding_mode", "zeros") != "zeros":
            raise ValueError("VariationalAffine supports Linear and zero-padded Conv1d/Conv2d")
        if method not in ("lrt", "fo", "rad"):
            raise ValueError("Unknown variational method " + str(method))
        if not math.isfinite(prior_loc) or not 0 < prior_scale < float("inf"):
            raise ValueError("Gaussian prior requires finite location and positive finite scale")
        self.operation = _OPERATORS[kind]
        self.geometry = (() if kind is nn.Linear else
                         (layer.stride, layer.padding, layer.dilation, layer.groups))
        self.input_channels = layer.in_features if kind is nn.Linear else layer.in_channels
        self.output_channels = layer.out_features if kind is nn.Linear else layer.out_channels
        self.method = method
        self.prior_loc, self.prior_scale = prior_loc, prior_scale
        self.sampling = None

        def posterior(parameter):
            if parameter is None:
                return None
            location = parameter if from_weights else torch.full_like(parameter, prior_loc)
            return WeightPosterior(location, initial_scale, radial=method == "rad")

        self.weight = posterior(layer.weight)
        self.bias = posterior(layer.bias)

    def activation_moments(self, x):
        """Return exact activation mean and marginal variance for batched inputs."""
        mean = self._affine(x, self.weight.location, self.bias.location if self.bias else None)
        variance = self._affine(x.pow(2), self.weight.variance,
                                self.bias.variance if self.bias else None)
        return mean, variance

    def _affine(self, x, weight, bias):
        return self.operation(x, weight, bias, *self.geometry)

    def _noise_shape(self, x, channels):
        if self.geometry:
            return (x.size(0), channels) + (1,) * (x.dim() - 2)
        return tuple(x.shape[:-1]) + (channels,)

    def _sign(self, x, channels):
        return x.new_empty(self._noise_shape(x, channels)).bernoulli_(0.5).mul_(2).sub_(1)

    def forward(self, x):
        """Transform a batch using the configured variational estimator."""
        sampling = self.sampling or (self.method if self.training else "mean")
        bias = self.bias
        if sampling == "lrt":
            mean, var = self.activation_moments(x)
            safe = var.clamp_min(1e-30).sqrt() * (var > 0).to(var.dtype)
            return mean + torch.randn_like(mean) * safe
        if sampling == "fo":
            mean = self._affine(x, self.weight.location, bias.location if bias else None)
            dw = torch.randn_like(self.weight.location) * self.weight.scale
            perturbation = self._affine(x * self._sign(x, self.input_channels), dw, None)
            noise = perturbation * self._sign(x, self.output_channels)
            if bias is not None:
                shape = self._noise_shape(x, self.output_channels)
                scale_shape = ((1, self.output_channels) + (1,) * (x.dim() - 2)
                               if self.geometry else (self.output_channels,))
                noise = noise + x.new_empty(shape).normal_() * bias.scale.reshape(scale_shape)
            return mean + noise
        if sampling == "mean":
            return self._affine(x, self.weight.location, bias.location if bias else None)
        return self._affine(x, self.weight.rsample(), bias.rsample() if bias else None)

    def kl(self, radial_estimator="analytic"):
        """Sum Gaussian-prior KLs for independent weight and bias events."""
        kl = self.weight.kl(self.prior_loc, self.prior_scale, radial_estimator)
        if self.bias is not None:
            kl = kl + self.bias.kl(self.prior_loc, self.prior_scale, radial_estimator)
        return kl


def bayesianize(module, **options):
    """Replace supported affine descendants and reject other trainable operations."""
    if type(module) in _OPERATORS:
        trainable = [parameter.requires_grad for parameter in module.parameters()]
        if not any(trainable):
            return module
        if not all(trainable):
            raise ValueError("Partly frozen affine layers are unsupported in variational backbones")
        return VariationalAffine(module, **options)
    if any(p.requires_grad for p in module.parameters(recurse=False)):
        raise ValueError("Unsupported trainable operation in variational backbone: "
                         + type(module).__name__)
    for name, child in module.named_children():
        setattr(module, name, bayesianize(child, **options))
    return module

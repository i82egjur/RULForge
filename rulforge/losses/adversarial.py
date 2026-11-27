"""Evidential regression and censored-trajectory GAN objectives."""
import math

import torch
from torch.nn import functional as F

from .regression import matching


def evidential_nll(params, y, regularization=1.0, eps=1e-6):
    r"""Score Normal–Inverse-Gamma predictions using their Student-t marginal.

    Parameters
    ----------
    params : tuple of torch.Tensor
        Normal–Inverse-Gamma parameters (gamma, nu, alpha, beta), each with
        batch elements. Gamma is location, nu and beta are positive and alpha
        exceeds one.
    y : torch.Tensor
        Normalized RUL values with one scalar per observation.
    regularization : float
        Coefficient for the evidential residual penalty. Default is ``1.0``.
    eps : float
        Numerical stabilization constant as used by this operation. Default is
        ``1e-06``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    The marginal Student-t uses degrees of freedom, location and scale. Parameter floors are applied before scoring.

    .. math::

        L=E[-\log t_{2\alpha}(y;\gamma,\sqrt{\beta(1+\nu)/(\alpha\nu)})+\lambda |y-\gamma|(2\nu+\alpha)].
    """
    

    gamma, nu, alpha, beta = [p.reshape(-1) for p in params]
    y = y.reshape(-1)
    matching(gamma, nu, alpha, beta, y)
    nu = nu.clamp(min=eps)
    alpha = alpha.clamp(min=1.0 + eps)
    beta = beta.clamp(min=eps)
    omega = 2.0 * beta * (1.0 + nu)
    error2 = (y - gamma).pow(2)
    nll = (0.5 * (math.log(math.pi) - torch.log(nu))
           - alpha * torch.log(omega)
           + (alpha + 0.5) * torch.log(nu * error2 + omega)
           + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    reg = (y - gamma).abs() * (2.0 * nu + alpha)
    return nll.mean() + regularization * reg.mean()



def gan_censored(prediction, time, censor_time, scale, real_features, neighbor_features,
                 generated_features, failure_weight=1.0, censor_weight=1.0,
                 matching_weight=0.0, generated_weight=0.0, epsilon=1e-6):
    r"""Penalize inconsistent failure times and censored feature mismatch.

    Parameters
    ----------
    prediction : torch.Tensor
        Normalized RUL targets predicted along one censored trajectory.
    time : torch.Tensor
        Observation times of shape (windows,) in censor time units.
    censor_time : torch.Tensor
        One time value giving the right-censoring endpoint.
    scale : float
        Multiplicative factor converting normalized RUL values to their
        original units.
    real_features : torch.Tensor
        Floating representations with a sample axis first and common trailing
        dimensions.
    neighbor_features : torch.Tensor
        Floating representations with a sample axis first and common trailing
        dimensions.
    generated_features : torch.Tensor
        Floating representations with a sample axis first and common trailing
        dimensions.
    failure_weight : float
        Weight on failure-time consistency. Default is ``1.0``.
    censor_weight : float
        Weight on predicted failures before the observed censor time. Default
        is ``1.0``.
    matching_weight : float
        Weight on the squared neighbor mean-feature discrepancy. Default is
        ``0.0``.
    generated_weight : float
        Weight on the generated contribution. Zero disables its contribution.
        Default is ``0.0``.
    epsilon : float
        Numerical stabilization constant as used by this operation. Default is
        ``1e-06``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    The implied failure time is f = time + scale times the RUL prediction. Here s is the RUL scale. Feature means are computed over samples.

    .. math::

        L=w_f E[(f-Ef)^2]/s^2+w_c E[(t_c-f)_+^2]/s^2+w_m\|\bar h_n-\bar h_r\|_2^2-w_g\log(\|\bar h_g-\bar h_r\|_1+\epsilon).
    """
    prediction, time = prediction.reshape(-1), time.reshape(-1)
    matching(prediction, time)
    if censor_time.numel() != 1 or scale <= 0:
        raise ValueError("Expected a scalar censor time and positive RUL scale")
    failure = time + prediction * scale
    failure_loss = ((failure - failure.mean()) / scale).pow(2).mean()
    censor_loss = (F.relu(censor_time.reshape(()) - failure) / scale).pow(2).mean()
    real_mean, neighbor_mean, generated_mean = (features.mean(0) for features in
                                               (real_features, neighbor_features, generated_features))
    matching(real_mean, neighbor_mean, generated_mean)
    feature_loss = (neighbor_mean - real_mean).pow(2).sum()
    generated_loss = -torch.log((generated_mean - real_mean).abs().sum() + epsilon)
    return (failure_weight * failure_loss + censor_weight * censor_loss
            + matching_weight * feature_loss + generated_weight * generated_loss)

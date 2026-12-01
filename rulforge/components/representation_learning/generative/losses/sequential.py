import torch

from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.generic.losses.gaussian import gaussian_kl
from rulforge.components.generic.losses.nll import normal_nll_elements


def sequential_elbo(output, target, kl_weight=1.0):
    r"""Compute the negative sequential ELBO for a Gaussian observation model.

    Parameters
    ----------
    output : mapping
        Observation mu and std of shape (batch, time, features), and mu_q,
        std_q, mu_p and std_p of shape (batch, time, latent).
    target : torch.Tensor
        Observation target of shape (batch, time, features) or (batch, time)
        for scalar observations. An included output target takes precedence.
    kl_weight : float
        Coefficient multiplying the KL divergence. Default is ``1.0``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=E_{b,t}[-\log p(y_{bt}\mid z_{bt})+\lambda D_{\rm KL}(q_{bt}\Vert p_{bt})].
    """
    target = output.get("target", target)
    if target.dim() == 2:
        target = target.unsqueeze(-1)
    mean, std = output["mu"], output["std"]
    BaseLoss.matching(mean, std, target)
    nll = normal_nll_elements(mean, std, target, torch.log).sum(dim=-1).mean()
    moments = [output[name] for name in ("mu_q", "std_q", "mu_p", "std_p")]
    BaseLoss.matching(*moments)
    kl = gaussian_kl(*moments).sum(dim=-1).mean()
    return add_weighted_terms(nll, (kl_weight, kl))

"""KL terms for variational latents, sampled embeddings and weight posteriors."""

import torch
from rulforge.core.distances import squared_difference
from rulforge.components.generic.losses.base import BaseLoss


class GaussianKL:
    """Evaluate factorized Gaussian KL terms in the supplied parameterization."""

    @staticmethod
    def standard_kl_logvar(mean, logvar, dim=1):
        r"""Compute diagonal Gaussian KL to a standard normal from log variances.

        Parameters
        ----------
        mean : torch.Tensor
            Floating Gaussian means with the same shape as their scales.
        logvar : torch.Tensor
            Natural log of Gaussian variance, elementwise aligned with mean.
        dim : int
            Axis holding the latent coordinates. Default is ``1``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\tfrac12 E_b\sum_d(\mu_d^2+\exp(v_d)-v_d-1).
        """
        BaseLoss.matching(mean, logvar)
        if mean.dim() < 2:
            raise ValueError("Expected a batch and a latent axis")
        return GaussianKL._standard_elements(mean, logvar.exp(), logvar).sum(dim=dim).mean()

    @staticmethod
    def standard_kl_scale(mean, std):
        r"""Compute diagonal Gaussian KL to a standard normal from standard
        deviations.

        Parameters
        ----------
        mean : torch.Tensor
            Floating Gaussian means with the same shape as their scales.
        std : torch.Tensor
            Positive Gaussian standard deviations, elementwise aligned with mean.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\tfrac12 E_b\sum_d(\mu_d^2+\sigma_d^2-2\log\sigma_d-1).
        """
        BaseLoss.matching(mean, std)
        return GaussianKL._standard_elements(mean, std.pow(2), 2.0 * std.log()).sum(dim=-1).mean()

    @staticmethod
    def sampled_kl(samples, epsilon=1e-6):
        r"""Estimate diagonal Gaussian KL using empirical latent moments.

        Parameters
        ----------
        samples : torch.Tensor
            Floating latent draws of shape (draws, batch, latent).
        epsilon : float
            Numerical stabilization constant as used by this operation. Default is
            ``1e-06``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        Variance is estimated with the population variance across draws, plus epsilon.

        .. math::

            L=\tfrac12 E_b\sum_d(\hat\mu_d^2+v_d-\log v_d-1).
        """
        if samples.dim() != 3 or not samples.numel():
            raise ValueError("Expected nonempty [draws, batch, latent] samples")
        mean = samples.mean(dim=0)
        var = samples.var(dim=0, unbiased=False) + epsilon
        return GaussianKL._standard_elements(mean, var, var.log()).sum(dim=-1).mean()

    @staticmethod
    def _standard_elements(mean, variance, log_variance):
        return 0.5 * (squared_difference(mean) + variance - log_variance - 1.0)

    @staticmethod
    def gaussian_kl(mean, std, prior_mean, prior_std):
        r"""Compute the elementwise KL from a Gaussian posterior to a Gaussian prior.

        Parameters
        ----------
        mean : torch.Tensor
            Floating Gaussian means with the same shape as their scales.
        std : torch.Tensor
            Positive Gaussian standard deviations, elementwise aligned with mean.
        prior_mean : float or torch.Tensor
            Location of the comparison Gaussian.
        prior_std : float or torch.Tensor
            Positive standard deviation of the zero-centered weight prior.

        Returns
        -------
        torch.Tensor
            Elementwise KL divergence in nats, broadcast to the posterior shape.

        Notes
        -----
        .. math::

            D_{\rm KL}(q\Vert p)=\log(\sigma_p/\sigma_q)+\frac{\sigma_q^2+(\mu_q-\mu_p)^2}{2\sigma_p^2}-\tfrac12.
        """
        return (torch.log(prior_std / std) +
                (std.pow(2) + squared_difference(mean, prior_mean)) / (2.0 * prior_std ** 2) - 0.5)


standard_kl_logvar = GaussianKL.standard_kl_logvar
standard_kl_scale = GaussianKL.standard_kl_scale
sampled_kl = GaussianKL.sampled_kl
gaussian_kl = GaussianKL.gaussian_kl

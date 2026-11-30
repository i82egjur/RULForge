"""KL terms for variational latents, sampled embeddings and weight posteriors."""
import math

import torch
from rulforge.core.distances import squared_difference
from torch.nn import functional as F
from rulforge.losses.base import BaseLoss
from rulforge.losses.regression.nll import normal_nll_elements


class GaussianKL:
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

    @staticmethod
    def flipout_kl(mean, rho, prior_std):
        r"""Sum the KL from Flipout weights to their zero-centered Gaussian prior.

        Parameters
        ----------
        mean : torch.Tensor
            Floating Gaussian means with the same shape as their scales.
        rho : torch.Tensor
            Unconstrained scale parameter mapped through softplus.
        prior_std : float or torch.Tensor
            Positive standard deviation of the zero-centered weight prior.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\sum_i D_{\mathrm{KL}}(\mathcal N(\mu_i,\operatorname{softplus}(\rho_i)^2)\Vert\mathcal N(0,\sigma_p^2)).
        """
        return GaussianKL.gaussian_kl(mean, F.softplus(rho), 0.0, prior_std).sum()

    @staticmethod
    def pooling_kl(log_prior, score, reduction="batchmean"):
        r"""Compute the pooling KL with a log-space prior input.

        Parameters
        ----------
        log_prior : torch.Tensor
            Log prior probabilities with the same shape as score.
        score : torch.Tensor
            Pooling probabilities aligned elementwise with the log prior.
        reduction : str
            Torch KL reduction, typically 'batchmean' for total divergence divided
            by batch size. Default is ``'batchmean'``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\operatorname{reduce}[q_i(\log q_i-\log p_i)].
        """
        BaseLoss.matching(log_prior, score)
        return F.kl_div(log_prior, score, reduction=reduction)

    @staticmethod
    def radial_gaussian_kl(location, scale, prior_loc, prior_scale, draw=None):
        """Compute KL from a radial event to a factorized Gaussian prior.

        Parameters
        ----------
        location, scale : torch.Tensor
            Aligned location and positive coordinate scales, with all axes forming
            a single event of size D.
        prior_loc, prior_scale : float
            Scalar Gaussian prior location and positive standard deviation.
        draw : torch.Tensor or None, optional
            Reparameterized radial event to estimate the prior cross-entropy.
            None integrates the cross-entropy analytically.

        Returns
        -------
        torch.Tensor
            Scalar KL, using exact radial entropy in both cases.

        Notes
        -----
        The whitened radius is half-normal and direction is uniform on the unit
        sphere. The polar Jacobian supplies a sphere area factor and radius
        raised to D - 1. The diagonal affine Jacobian supplies the product of
        scales. The marginal variance is scale squared divided by D.

        References
        ----------
        Farquhar, Osborne and Gal (2020). https://arxiv.org/abs/1907.00865
        """
        size = location.numel()
        log_sphere = math.log(2.) + size / 2. * math.log(math.pi) - math.lgamma(size / 2.)
        expected_log_radius = -(0.5772156649015329 + math.log(2.)) / 2.
        log_q = (0.5 * math.log(2. / math.pi) - 0.5 - log_sphere
                 - (size - 1) * expected_log_radius - scale.log().sum())
        if draw is None:
            squared = ((location - prior_loc) / prior_scale).pow(2)
            squared = squared + (scale / prior_scale).pow(2) / size
            cross_entropy = 0.5 * squared.sum() + size * (math.log(prior_scale) + 0.5 * math.log(2. * math.pi))
        else:
            cross_entropy = normal_nll_elements(prior_loc, prior_scale, draw, math.log).sum()
        return log_q + cross_entropy


standard_kl_logvar = GaussianKL.standard_kl_logvar
standard_kl_scale = GaussianKL.standard_kl_scale
sampled_kl = GaussianKL.sampled_kl
gaussian_kl = GaussianKL.gaussian_kl
flipout_kl = GaussianKL.flipout_kl
pooling_kl = GaussianKL.pooling_kl
radial_gaussian_kl = GaussianKL.radial_gaussian_kl

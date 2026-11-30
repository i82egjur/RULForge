"""Objectives for variational reconstruction and probabilistic prediction."""
import torch
from rulforge.losses.regression.squared_error import SquaredErrorLoss
from .composite import add_weighted_terms

from rulforge.losses.regression.nll import gaussian_nll, normal_nll_elements
from rulforge.losses.regularization.gaussian import gaussian_kl, standard_kl_logvar
from rulforge.losses.base import BaseLoss

_mse = SquaredErrorLoss()


class VariationalObjective:
    @staticmethod
    def variational_mse(prediction, target, mean, logvar, kl_weight=1.0, kl_dim=1):
        r"""Combine mean squared error and a diagonal latent KL penalty.

        Parameters
        ----------
        prediction : torch.Tensor
            Floating forecasts with the same shape and units as target.
        target : torch.Tensor
            Floating targets with one value per forecast.
        mean : torch.Tensor
            Floating Gaussian means with the same shape as their scales.
        logvar : torch.Tensor
            Natural log of Gaussian variance, elementwise aligned with mean.
        kl_weight : float
            Coefficient multiplying the KL divergence. Default is ``1.0``.
        kl_dim : int
            Axis to sum in the KL. Set to -1 for per-step latent vectors in
            (batch, time, latent) tensors. The default preserves axis 1.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\operatorname{MSE}(\hat y,y)+\lambda D_{\rm KL}(q\Vert\mathcal N(0,I)).
        """
        return add_weighted_terms(_mse(prediction, target), (kl_weight, standard_kl_logvar(mean, logvar, dim=kl_dim)))

    @staticmethod
    def bayesian_gaussian(mean, std, target, kl, kl_weight=1e-6, reduction="mean"):
        r"""Combine Gaussian NLL and a weighted Bayesian parameter KL.

        Parameters
        ----------
        mean : torch.Tensor
            Floating Gaussian means with the same shape as their scales.
        std : torch.Tensor
            Positive Gaussian standard deviations, elementwise aligned with mean.
        target : torch.Tensor
            Floating targets with one value per forecast.
        kl : torch.Tensor
            Scalar KL divergence in nats.
        kl_weight : float
            Coefficient multiplying the KL divergence. Default is ``1e-06``.
        reduction : {'mean', 'sum', 'none'}
            Reduce over all elements or keep the elementwise result. Default is
            ``'mean'``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=\operatorname{NLL}(y;\mu,\sigma)+\lambda D_{\rm KL}(q\Vert p).
        """
        return add_weighted_terms(gaussian_nll(mean, std, target, reduction=reduction), (kl_weight, kl))

    @staticmethod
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

    @staticmethod
    def negative_weight_elbo(mean_nll, kl, dataset_size, input_elements=1):
        """Scale minibatch mean NLL and a global weight KL once.

        Parameters
        ----------
        mean_nll : torch.Tensor
            Gaussian NLL averaged over observations and stochastic passes.
        kl : torch.Tensor
            Global KL summed over all weight and bias events.
        dataset_size : int
            Number of observations in the training objective's data plate.
        input_elements : int, optional
            Common divisor. The BayesRUL configuration uses window length times
            number of features. The conventional per-observation ELBO uses one.

        Returns
        -------
        torch.Tensor
            Negative ELBO equal to (mean_nll + kl / dataset_size) / input_elements.
        """
        if dataset_size < 1 or input_elements < 1:
            raise ValueError("ELBO requires positive dataset size and input element count")
        return (mean_nll + kl / dataset_size) / input_elements


variational_mse = VariationalObjective.variational_mse
bayesian_gaussian = VariationalObjective.bayesian_gaussian
sequential_elbo = VariationalObjective.sequential_elbo
negative_weight_elbo = VariationalObjective.negative_weight_elbo

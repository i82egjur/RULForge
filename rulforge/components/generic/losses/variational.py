"""Objectives for variational reconstruction and probabilistic prediction."""
from rulforge.components.generic.losses.squared_error import SquaredErrorLoss
from rulforge.components.generic.losses.composite import add_weighted_terms

from rulforge.components.generic.losses.gaussian import standard_kl_logvar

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


variational_mse = VariationalObjective.variational_mse

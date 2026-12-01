import math
import torch
from rulforge.core.distances import absolute_difference, squared_difference
from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.composite import add_weighted_terms


class EvidentialObjective:
    @staticmethod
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
        BaseLoss.matching(gamma, nu, alpha, beta, y)
        nu = nu.clamp(min=eps)
        alpha = alpha.clamp(min=1.0 + eps)
        beta = beta.clamp(min=eps)
        omega = 2.0 * beta * (1.0 + nu)
        error2 = squared_difference(y, gamma)
        nll = (0.5 * (math.log(math.pi) - torch.log(nu))
               - alpha * torch.log(omega)
               + (alpha + 0.5) * torch.log(nu * error2 + omega)
               + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
        reg = absolute_difference(y, gamma) * (2.0 * nu + alpha)
        return add_weighted_terms(nll.mean(), (regularization, reg.mean()))


evidential_nll = EvidentialObjective.evidential_nll

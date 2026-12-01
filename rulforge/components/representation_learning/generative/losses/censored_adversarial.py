"""Evidential regression and censored-trajectory GAN objectives."""

import torch
from rulforge.core.distances import absolute_difference, squared_difference
from torch.nn import functional as F
from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.generic.losses.squared_error import mean_squared_residual


class CensoredAdversarialLoss:
    @staticmethod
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
        BaseLoss.matching(prediction, time)
        if censor_time.numel() != 1 or scale <= 0:
            raise ValueError("Expected a scalar censor time and positive RUL scale")
        failure = time + prediction * scale
        failure_loss = mean_squared_residual((failure - failure.mean()) / scale)
        censor_loss = mean_squared_residual(F.relu(censor_time.reshape(()) - failure) / scale)
        real_mean, neighbor_mean, generated_mean = (features.mean(0) for features in
                                                   (real_features, neighbor_features, generated_features))
        BaseLoss.matching(real_mean, neighbor_mean, generated_mean)
        feature_loss = squared_difference(neighbor_mean, real_mean).sum()
        generated_loss = -torch.log(absolute_difference(generated_mean, real_mean).sum() + epsilon)
        return add_weighted_terms(failure_weight * failure_loss, (censor_weight, censor_loss),
                                  (matching_weight, feature_loss), (generated_weight, generated_loss))


gan_censored = CensoredAdversarialLoss.gan_censored

from rulforge.components.generic.losses.base import BaseLoss
from rulforge.core.distances import squared_difference
"""DynamicsLoss implementation."""


class DynamicsLoss:
    @staticmethod
    def koopman_consistency(target, prediction):
        r"""Average the squared Euclidean error in the predicted observables.

        Parameters
        ----------
        target : torch.Tensor
            Floating targets with one value per forecast.
        prediction : torch.Tensor
            Floating forecasts with the same shape and units as target.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        The square error is summed over the last axis and averaged over all other axes.

        .. math::

            L=E_b\|z_b-\hat z_b\|_2^2.
        """
        BaseLoss.matching(target, prediction)
        if target.dim() < 2:
            raise ValueError("Expected a batch and latent dimensions")
        return squared_difference(target, prediction).sum(dim=-1).mean()


koopman_consistency = DynamicsLoss.koopman_consistency

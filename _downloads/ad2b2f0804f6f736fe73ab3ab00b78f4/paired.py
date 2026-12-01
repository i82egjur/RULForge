"""Objectives with paired predictions or multiple differently shaped inputs."""

from rulforge.components.generic.losses.mae import MAELoss
from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.composite import add_weighted_terms

_mae = MAELoss()


class PairedLoss:
    @staticmethod
    def siamese_mae(first, second, gap, target_first, target_second, weight=1.0):
        """Sum endpoint and signed difference errors for a Siamese pair.

        Parameters
        ----------
        first : torch.Tensor
            Floating endpoint or signed gap values with matching shapes.
        second : torch.Tensor
            Floating endpoint or signed gap values with matching shapes.
        gap : torch.Tensor
            Floating endpoint or signed gap values with matching shapes.
        target_first : torch.Tensor
            Floating endpoint or signed gap values with matching shapes.
        target_second : torch.Tensor
            Floating endpoint or signed gap values with matching shapes.
        weight : float
            Coefficient multiplying the auxiliary term. Default is ``1.0``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=E|p_1-y_1|+E|p_2-y_2|+wE|g-(y_1-y_2)|.
        """
        BaseLoss.matching(first, second, gap, target_first, target_second)
        return add_weighted_terms(_mae(first, target_first) + _mae(second, target_second),
                                  (weight, _mae(gap, target_first - target_second)))


siamese_mae = PairedLoss.siamese_mae

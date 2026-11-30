"""Objectives with paired predictions or multiple differently shaped inputs."""

from rulforge.losses.regression.mae import MAELoss
from rulforge.losses.regression.squared_error import SquaredErrorLoss
from rulforge.losses.base import BaseLoss
from .composite import add_weighted_terms

_mae = MAELoss()
_mse = SquaredErrorLoss()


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

    @staticmethod
    def similarity_reconstruction(reconstruction, signal, prediction, target, mask,
                                  reconstruction_weight=1.0, supervision_weight=1.0):
        r"""Combine masked sensor reconstruction and health-indicator supervision.

        Parameters
        ----------
        reconstruction : torch.Tensor
            Reconstructed signal with the shape of its target.
        signal : torch.Tensor
            Sensor target of shape (batch, time, features).
        prediction : torch.Tensor
            Health-indicator values of shape (batch, time, 1).
        target : torch.Tensor
            Health-indicator targets of shape (batch, time).
        mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time). True selects observed
            locations.
        reconstruction_weight : float
            Coefficient for the sensor reconstruction term. Default is ``1.0``.
        supervision_weight : float
            Coefficient for the supervised prediction term. Default is ``1.0``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        .. math::

            L=w_r\operatorname{MSE}(\hat x,x)+w_s\operatorname{MSE}(\hat h,h).
        """
        prediction = prediction.squeeze(-1)
        if mask is not None:
            reconstruction, signal = reconstruction[mask], signal[mask]
            prediction, target = prediction[mask], target[mask]
        return add_weighted_terms(reconstruction_weight * _mse(reconstruction, signal),
                                  (supervision_weight, _mse(prediction, target)))


siamese_mae = PairedLoss.siamese_mae
similarity_reconstruction = PairedLoss.similarity_reconstruction

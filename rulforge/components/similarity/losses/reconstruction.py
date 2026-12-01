from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.generic.losses.squared_error import SquaredErrorLoss

_mse = SquaredErrorLoss()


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

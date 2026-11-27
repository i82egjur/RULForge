"""Objectives with paired predictions or multiple differently shaped inputs."""
from torch.nn import functional as F

from .regression import matching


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
    matching(first, second, gap, target_first, target_second)
    return (F.l1_loss(first, target_first) + F.l1_loss(second, target_second)
            + weight * F.l1_loss(gap, target_first - target_second))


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
    matching(reconstruction, signal)
    matching(prediction, target)
    return (reconstruction_weight * F.mse_loss(reconstruction, signal)
            + supervision_weight * F.mse_loss(prediction, target))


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
    matching(target, prediction)
    if target.dim() < 2:
        raise ValueError("Expected a batch and latent dimensions")
    return (target - prediction).pow(2).sum(dim=-1).mean()


def rbm_phase_statistics(interaction, visible, hidden, visible_bias, hidden_bias):
    r"""Compute the interaction and bias statistic for one RBM phase.

    Parameters
    ----------
    interaction : torch.Tensor
        Convolutional visible-to-hidden interaction, with the same shape as
        hidden.
    visible : torch.Tensor
        Floating visible or hidden activation of shape (batch, channels, time).
    hidden : torch.Tensor
        Floating visible or hidden activation of shape (batch, channels, time).
    visible_bias : torch.Tensor
        Learned convolutional bias broadcast over the visible or hidden
        statistics.
    hidden_bias : torch.Tensor
        Learned convolutional bias broadcast over the visible or hidden
        statistics.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    The bias terms average over the first and last axes of the phase activations.

    .. math::

        S=\sum (W*v)h+\sum b_v\bar v+\sum b_h\bar h.
    """
    return ((interaction * hidden).sum()
            + (visible_bias * visible.mean(dim=0, keepdim=True).mean(dim=-1, keepdim=True)).sum()
            + (hidden_bias * hidden.mean(dim=0, keepdim=True).mean(dim=-1, keepdim=True)).sum())


def rbm_contrastive_divergence(positive, negative):
    r"""Subtract the positive phase statistic from the negative phase statistic.

    Parameters
    ----------
    positive : torch.Tensor
        Scalar phase statistic.
    negative : torch.Tensor
        Scalar phase statistic.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=S_{\mathrm{negative}}-S_{\mathrm{positive}}.
    """
    if positive.dim() != 0 or negative.dim() != 0:
        raise ValueError("Expected scalar positive and negative phase statistics")
    return negative - positive


def add_weighted_terms(primary, *terms):
    r"""Add independently reduced regularizers to a primary objective.

    Parameters
    ----------
    primary : torch.Tensor
        Scalar objective to which the weighted values are added.
    *terms : tuple of (float, torch.Tensor)
        Pairs of a weight and an already reduced loss.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=L_0+\sum_i w_iL_i.
    """
    for weight, value in terms:
        primary = primary + weight * value
    return primary

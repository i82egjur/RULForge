from rulforge.components.generic.losses.base import BaseLoss
from rulforge.core.distances import squared_difference


def ewc_penalty(parameters, fisher, reference, weight):
    r"""Penalize deviations from a Fisher-weighted parameter reference.

    Parameters
    ----------
    parameters : iterable
        Model parameters participating in optimization or regularization.
    fisher : mapping
        Diagonal Fisher tensors keyed by parameter name.
    reference : mapping or torch.Tensor or None
        Reference parameter values or reference trajectory ID, as required by
        the objective.
    weight : float
        Coefficient multiplying the auxiliary term.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    The sum covers trainable parameters present in the Fisher mapping.

    .. math::

        L=\tfrac{w}{2}\sum_k F_k(\theta_k-\theta^*_k)^2.
    """
    penalty = None
    for name, param in parameters:
        if penalty is None:
            penalty = param.new_zeros(())
        if param.requires_grad and name in fisher:
            BaseLoss.matching(param, fisher[name], reference[name])
            penalty = penalty + (fisher[name] * squared_difference(param, reference[name])).sum()
    if penalty is None:
        raise ValueError("EWC requires at least one model parameter")
    return 0.5 * weight * penalty

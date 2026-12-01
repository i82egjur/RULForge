from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.generic.losses.nll import gaussian_nll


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

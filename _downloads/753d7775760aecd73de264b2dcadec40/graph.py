from torch.nn import functional as F

from rulforge.components.generic.losses.base import BaseLoss
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.generic.losses.squared_error import root_mean_square
from rulforge.core.distances import euclidean_distance


def pooling_kl(log_prior, score, reduction="batchmean"):
    r"""Compute the pooling KL with a log-space prior input.

    Parameters
    ----------
    log_prior : torch.Tensor
        Log prior probabilities with the same shape as score.
    score : torch.Tensor
        Pooling probabilities aligned elementwise with the log prior.
    reduction : str
        Torch KL reduction, typically 'batchmean' for total divergence divided
        by batch size. Default is ``'batchmean'``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=\operatorname{reduce}[q_i(\log q_i-\log p_i)].
    """
    BaseLoss.matching(log_prior, score)
    return F.kl_div(log_prior, score, reduction=reduction)


def graph_smoothness(features, adjacency, gamma):
    r"""Penalize large feature differences on strongly connected edges.

    Parameters
    ----------
    features : torch.Tensor
        Floating node features of shape (batch, nodes, features).
    adjacency : torch.Tensor
        Edge weights of shape (batch, nodes, nodes).
    gamma : float
        Weight on the root mean square adjacency penalty.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=E_{b,i,j}[A_{bij}\|h_{bi}-h_{bj}\|_2^2]+\gamma\sqrt{E[A^2]}.
    """
    if (features.dim() != 3 or not features.numel() or adjacency.shape !=
            (features.size(0), features.size(1), features.size(1))):
        raise ValueError("Expected [batch, nodes, features] and [batch, nodes, nodes]")
    distances = euclidean_distance(features.unsqueeze(-3), features.unsqueeze(-2), squared=True)
    return add_weighted_terms((distances * adjacency).mean(), (gamma, root_mean_square(adjacency)))

"""Balanced, debiased entropic transport with the SamplesLoss p=2 convention."""
import math

import torch


def _transport(x, y, epsilon):
    """Solve balanced entropic transport on uniformly weighted clouds.

    The dual updates use detached double-precision costs with annealing
    followed by a bounded solve at the requested regularization. The
    returned value keeps the cost gradient at the resulting frozen plan.

    Parameters
    ----------
    x, y : torch.Tensor
        Nonempty floating clouds of shape (points_x, features) and
        (points_y, features), with a common feature width.
    epsilon : float
        Positive entropy regularization coefficient in squared feature units.

    Returns
    -------
    torch.Tensor
        Scalar regularized cost in the input cost dtype.
    """
    cost = (x[:, None] - y[None, :]).pow(2).sum(dim=-1) * 0.5
    log_a, log_b = -math.log(len(x)), -math.log(len(y))
    # Envelope theorem: evaluate the cost gradient at the detached optimal plan.
    with torch.no_grad():
        work = cost.detach().double()
        f, g = work.new_zeros(len(x)), work.new_zeros(len(y))
        temperature = max(2 * work.max().item(), epsilon)
        while temperature > epsilon:
            for _ in range(4):
                f = -temperature * torch.logsumexp(
                    (g[None, :] - work) / temperature + log_b, dim=1)
                g = -temperature * torch.logsumexp(
                    (f[:, None] - work) / temperature + log_a, dim=0)
            temperature *= 0.25
        for iteration in range(400):
            f = -epsilon * torch.logsumexp((g[None, :] - work) / epsilon + log_b, dim=1)
            g = -epsilon * torch.logsumexp((f[:, None] - work) / epsilon + log_a, dim=0)
            if iteration % 10 == 0:
                log_density = (f[:, None] + g[None, :] - work) / epsilon
                if (torch.logsumexp(log_density + log_b, dim=1).abs().max().item()
                        < 1e-5):
                    break
        log_density = (f[:, None] + g[None, :] - work) / epsilon
        plan = (log_density + log_a + log_b).exp()
        kl = (plan * log_density).sum()
    return ((plan * cost.double()).sum() + epsilon * kl).to(cost.dtype)


def sinkhorn_divergence(x, y, blur=0.05):
    r"""Compute balanced debiased Sinkhorn divergence between uniform point
    clouds.

    Parameters
    ----------
    x : torch.Tensor
        Floating cloud of shape (points_x, features), or (points_x,) for one
        feature.
    y : torch.Tensor
        Floating cloud of shape (points_y, features), sharing the width of x.
    blur : float
        Positive blur length. Its square sets the entropic regularization.
        Default is ``0.05``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    Transport uses half the squared Euclidean cost and KL regularization relative to the uniform product marginals. Epsilon is blur squared.

    .. math::

        S_\epsilon(x,y)=\operatorname{OT}_\epsilon(x,y)-\tfrac12\operatorname{OT}_\epsilon(x,x)-\tfrac12\operatorname{OT}_\epsilon(y,y).
    """
    if x.dim() not in (1, 2) or y.dim() not in (1, 2) or not x.numel() or not y.numel():
        raise ValueError("Expected two nonempty point clouds")
    x = x.reshape(len(x), -1)
    y = y.reshape(len(y), -1)
    if x.size(1) != y.size(1):
        raise ValueError("Point clouds must have the same feature width")
    epsilon = blur ** 2
    return _transport(x, y, epsilon) - (_transport(x, x, epsilon) + _transport(y, y, epsilon)) / 2


def integrated_sinkhorn_over_rul_geomloss(scores_A, ruls_A, scores_B, ruls_B,
                                          sinkhorn_loss, num_points, window_ratio, min_points):
    r"""Integrate local transport discrepancies over the shared RUL range.

    Parameters
    ----------
    scores_A : torch.Tensor
        Floating scores of shape (observations,) or (observations, features).
    ruls_A : torch.Tensor or None
        RUL coordinates aligned with scores, in a common unit.
    scores_B : torch.Tensor
        Floating scores of shape (observations,) or (observations, features).
    ruls_B : torch.Tensor or None
        RUL coordinates aligned with scores, in a common unit.
    sinkhorn_loss : callable
        Transport criterion applied to two local score clouds.
    num_points : int
        Positive number of RUL grid points over the shared label range.
    window_ratio : float
        Relative half-width of the window around each RUL grid point.
    min_points : int
        Minimum number of observations required in each local point cloud.

    Returns
    -------
    tuple
        Scalar integral, RUL grid tensor and list of retained local loss
        tensors.

    Notes
    -----
    .. math::

        L=(r_{\max}-r_{\min}) E_{g\in G_{\mathrm{valid}}}[S(x_g,y_g)].
    """
    r_min = max(ruls_A.min().item(), ruls_B.min().item())
    r_max = min(ruls_A.max().item(), ruls_B.max().item())
    if r_max <= r_min:
        return scores_A.sum() * 0, scores_A.new_empty(0), []
    r_grid = torch.linspace(r_min, r_max, num_points, device=scores_A.device)
    window = window_ratio * (r_max - r_min)
    losses = []
    for r in r_grid:
        z_a = scores_A[(ruls_A - r).abs() <= window]
        z_b = scores_B[(ruls_B - r).abs() <= window]
        if len(z_a) >= min_points and len(z_b) >= min_points:
            losses.append(sinkhorn_loss(z_a, z_b))
    integral = torch.stack(losses).mean() * (r_max - r_min) if losses else scores_A.sum() * 0
    return integral, r_grid, losses


def distribution_loss(ruls, scores, fail_ids, sinkhorn_loss, uncensored, num_points, window_ratio, min_points):
    r"""Average RUL-conditioned transport to the complete reference trajectory.

    Parameters
    ----------
    ruls : torch.Tensor or None
        RUL coordinates aligned with scores, in a common unit.
    scores : torch.Tensor
        Floating scores of shape (observations,) or (observations, features).
    fail_ids : torch.Tensor or None
        Integer trajectory IDs of shape (batch,) for conditional comparisons.
    sinkhorn_loss : callable
        Transport criterion applied to two local score clouds.
    uncensored : torch.Tensor
        Reference trajectory identifier; the first element is used.
    num_points : int
        Positive number of RUL grid points over the shared label range.
    window_ratio : float
        Relative half-width of the window around each RUL grid point.
    min_points : int
        Minimum number of observations required in each local point cloud.

    Returns
    -------
    torch.Tensor
        Scalar mean conditional transport, with differentiable zero if required
        trajectory groups are absent.

    Notes
    -----
    At least three distinct trajectories and observations from the complete reference are required for a nonzero objective.

    .. math::

        L=|\mathcal U|^{-1}\sum_{u\in\mathcal U}L_{\mathrm{conditional}}(u,u_{\mathrm{ref}}).
    """
    fail_ids_unique = torch.unique(fail_ids)
    reference = uncensored.reshape(-1)[0].item()
    mask_reference = fail_ids == reference
    if len(fail_ids_unique) < 3 or not mask_reference.any().item():
        return scores.sum() * 0
    losses = []
    for engine in fail_ids_unique:
        mask = fail_ids == engine
        losses.append(integrated_sinkhorn_over_rul_geomloss(
            scores[mask], ruls[mask], scores[mask_reference], ruls[mask_reference],
            sinkhorn_loss, num_points, window_ratio, min_points)[0])
    return torch.stack(losses).mean()


def pair_gap(change, gap, margin=0.1):
    r"""Penalize signed score changes outside the allowed time-gap margin.

    Parameters
    ----------
    change : torch.Tensor
        Signed score changes of shape (pairs,) or (pairs, score_features).
    gap : torch.Tensor
        Signed age difference of shape (pairs,), in the same units as change.
    margin : float
        Nonnegative tolerance for the score-gap discrepancy. Default is
        ``0.1``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    .. math::

        L=E[(|\Delta s-\Delta t|-m)_+].
    """
    if change.dim() not in (1, 2) or gap.dim() != 1 or change.size(0) != gap.size(0):
        raise ValueError("Expected signed score changes and cycle gaps for the same pairs")
    if not change.numel():
        return change.sum() * 0.0
    gap = gap.reshape(-1, *([1] * (change.dim() - 1)))
    return ((change - gap).abs() - margin).relu().mean()


def tuplet_gap(scores, cycle, tuplets, margin=0.1):
    """Average the margin violation over forward pairs in each tuplet.

    Parameters
    ----------
    scores : torch.Tensor
        Floating scores of shape (observations,) or (observations, features).
    cycle : torch.Tensor
        Age vector of shape (batch,), in the same units as the ranking score.
    tuplets : sequence of sequence of int
        Equal-length groups of batch indices, each with at least two
        observations.
    margin : float
        Nonnegative tolerance for the score-gap discrepancy. Default is
        ``0.1``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.
    """
    if scores.dim() not in (1, 2) or cycle.dim() != 1 or cycle.size(0) != scores.size(0):
        raise ValueError("Expected scores and a cycle vector with the same batch size")
    if not tuplets:
        return scores.sum() * 0
    tuplets = torch.tensor(tuplets, device=scores.device, dtype=torch.long)
    if tuplets.dim() != 2 or tuplets.size(1) < 2:
        raise ValueError("Expected equal-length tuplets containing at least two indices")
    index = torch.arange(tuplets.size(1), device=scores.device)
    pairs = (index[:, None] < index[None, :]).nonzero()
    i, j = tuplets[:, pairs[:, 0]], tuplets[:, pairs[:, 1]]
    gap = cycle[j] - cycle[i]
    mask = gap > 0
    if not mask.any().item():
        return scores.sum() * 0
    change = scores[j[mask]] - scores[i[mask]]
    return pair_gap(change, gap[mask], margin=margin)


def proposal_ranking(scores, cycle, tuplets, rul=None, fail_ids=None, reference=None,
                     sinkhorn=None, margin=0.1, weights=None,
                     num_points=5, window_ratio=0.2, min_points=3):
    r"""Combine chronological tuplet ranking and optional conditional transport.

    Parameters
    ----------
    scores : torch.Tensor
        Floating scores of shape (observations,) or (observations, features).
    cycle : torch.Tensor
        Age vector of shape (batch,), in the same units as the ranking score.
    tuplets : sequence of sequence of int
        Equal-length groups of batch indices, each with at least two
        observations.
    rul : torch.Tensor or None
        RUL coordinates aligned with scores, in a common unit. Default is
        ``None``.
    fail_ids : torch.Tensor or None
        Integer trajectory IDs of shape (batch,) for conditional comparisons.
        Default is ``None``.
    reference : mapping or torch.Tensor or None
        Reference parameter values or reference trajectory ID, as required by
        the objective. Default is ``None``.
    sinkhorn : callable or None
        Transport criterion applied to two local score clouds. Default is
        ``None``.
    margin : float
        Nonnegative tolerance for the score-gap discrepancy. Default is
        ``0.1``.
    weights : sequence of float or None
        Ranking and transport weights in that order. Default is ``None``.
    num_points : int
        Positive number of RUL grid points over the shared label range. Default
        is ``5``.
    window_ratio : float
        Relative half-width of the window around each RUL grid point. Default
        is ``0.2``.
    min_points : int
        Minimum number of observations required in each local point cloud.
        Default is ``3``.

    Returns
    -------
    torch.Tensor
        Loss tensor. Reduced objectives return a scalar.

    Notes
    -----
    Omitting RUL coordinates returns the unweighted ranking term alone.

    .. math::

        L=w_0L_{\mathrm{order}}+w_1L_{\mathrm{transport}}.
    """
    order = tuplet_gap(scores, cycle, tuplets, margin=margin)
    if rul is None:
        return order
    if weights is None or sinkhorn is None or reference is None or fail_ids is None:
        raise ValueError("Transport requires weights, a Sinkhorn criterion, trajectory IDs and a reference")
    transport = distribution_loss(rul, scores, fail_ids, sinkhorn, reference,
                                  num_points, window_ratio, min_points)
    return weights[0] * order + weights[1] * transport

"""Supervised contrastive regression on paired views of sensor windows."""
import torch
import torch.nn.functional as F
from rulforge.core.distances import absolute_difference, euclidean_distance


class SupervisedContrastiveLoss:
    @staticmethod
    def supcr_loss(z1, z2, y, tau=0.5, normalize=False, squared=True):
        r"""Rank paired-view embedding distances by differences in RUL.

        Parameters
        ----------
        z1 : torch.Tensor
            Floating embeddings for the first view of shape (batch, embedding).
        z2 : torch.Tensor
            Floating embeddings for the second view, aligned with z1.
        y : torch.Tensor
            One RUL label per paired observation.
        tau : float
            Positive temperature dividing embedding similarities. Default is
            ``0.5``.
        normalize : bool
            L2-normalize embeddings before comparing distances. Default is
            ``False``.
        squared : bool
            Use squared Euclidean distances for similarities when true. Default is
            ``True``.

        Returns
        -------
        torch.Tensor
            Loss tensor. Reduced objectives return a scalar.

        Notes
        -----
        Concatenate both views and duplicate the labels. Similarity is negative Euclidean distance, squared by default.

        .. math::

            L=-E_{i\ne j}\log\frac{\exp(s_{ij}/\tau)}{\sum_{k\ne i:\,|y_i-y_k|\ge |y_i-y_j|}\exp(s_{ik}/\tau)}.
        """
        if z1.dim() != 2 or z1.shape != z2.shape or not z1.numel() or y.numel() != z1.size(0):
            raise ValueError("Expected paired [batch, features] embeddings and one label per pair")
        y = y.reshape(-1)
        v = torch.cat([z1, z2], dim=0)          # (N=2B, D)
        if normalize:
            v = F.normalize(v, p=2, dim=1)

        y = torch.cat([y, y], dim=0).view(-1)   # (N,)
        N = v.size(0)

        # Pairwise distance on labels (L1)
        Dy = absolute_difference(y.unsqueeze(1), y.unsqueeze(0))   # (N, N)

        # Similarity matrix: -||v_i - v_j||^2  (or -||.|| if squared=False)
        S = -euclidean_distance(v.unsqueeze(1), v.unsqueeze(0), squared=squared)
        S_tau = S / tau

        loss_rows = []
        # For each anchor i compute li_j for all j (vectorized over j, but loop over i to avoid N^3)
        for i in range(N):
            S_i = S_tau[i]            # (N,)
            Dy_i = Dy[i]              # (N,)

            # mask[j, k] = True iff Dy_i[k] >= Dy_i[j]
            # Build it as (N, N) where rows index j and cols index k
            mask = Dy_i.unsqueeze(0) >= Dy_i.unsqueeze(1)   # (N, N)
            # exclude k == i
            mask[:, i] = 0

            # For each j we need logsumexp over k such that mask[j,k] == True
            # Expand S_i to (N, N) with rows j
            S_i_expand = S_i.unsqueeze(0).expand(N, N)      # (N, N)
            S_i_expand = S_i_expand.masked_fill(mask == 0, float('-inf'))  # invalid -> -inf

            # lse_j for all j
            lse = torch.logsumexp(S_i_expand, dim=1)        # (N,)
            li_j = S_i - lse                                # (N,)

            # set j == i to zero (we don't include self-pair)
            li_j[i] = 0.0
            loss_rows.append(li_j)

        LI = torch.stack(loss_rows, dim=0)   # (N, N)
        # average over j != i: each row has exactly (N-1) valid j
        denom = (N - 1)
        loss = - (LI.sum(dim=1) / denom).mean()
        return loss


supcr_loss = SupervisedContrastiveLoss.supcr_loss

"""Numerical diagnostics for temporal latent representations."""

import numpy as np
from sklearn.isotonic import IsotonicRegression

from rulforge.core.distances import euclidean_distance, absolute_difference


class RepresentationMetrics:
    """Compare Euclidean latent distances with absolute temporal distances.

    Notes
    -----
    The class also exposes kruskal_stress and triplet_accuracy as static
    methods.
    """


    @staticmethod
    def concordance_index(z, labels, trajectory_ids=None, pair_mode="all",
                          max_pairs=40000, seed=0):
        r"""Measure whether relative latent distances agree with relative temporal
        distances.

        Parameters
        ----------
        z : numpy.ndarray
            Floating latent coordinates of shape (observations, latent_features).
        labels : numpy.ndarray
            Temporal coordinates of shape (observations,) in consistent units.
        trajectory_ids : array-like or None
            One trajectory ID for each observation. Required for intra- and
            inter-trajectory comparisons. Default is ``None``.
        pair_mode : {'all', 'intra', 'inter'}
            Use all comparisons, within-trajectory comparisons or cross-trajectory
            comparisons. Default is ``'all'``.
        max_pairs : int or None
            Positive cap on sampled pairs. None uses all eligible pairs. Default is
            ``40000``.
        seed : int or None
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``0``.

        Returns
        -------
        float
            Pair-distance concordance, with half credit for latent ties and NaN
            when comparisons are degenerate.

        Notes
        -----
        Comparisons with equal temporal distance are excluded.

        .. math::

            C=(n_{\mathrm{agree}}+\tfrac12 n_{\mathrm{latent\ ties}})/n_{\mathrm{comparable}}.
        """
        i, j = RepresentationMetrics._pair_indices(len(labels), trajectory_ids, pair_mode, max_pairs, seed)
        if not len(i):
            return float("nan")
        latent = euclidean_distance(z[i], z[j])
        temporal = absolute_difference(labels[i], labels[j])
        if not np.isfinite(latent).all() or not np.isfinite(temporal).all():
            return float("nan")
        # Count inversions across strictly ordered temporal-distance groups.
        # A Fenwick tree counts earlier latent ranks in O(P log P) time and O(P) memory.
        order = np.argsort(temporal, kind="mergesort")
        _, ranks = np.unique(latent[order], return_inverse=True)
        cuts = np.r_[0, np.flatnonzero(np.diff(temporal[order])) + 1, len(order)]
        tree = [0] * (int(ranks.max()) + 2)

        def prefix(index):
            total = 0
            while index:
                total += tree[index]
                index -= index & -index
            return total

        correct = comparable = 0
        for start, end in zip(cuts[:-1], cuts[1:]):
            comparable += int(start) * int(end - start)
            for rank in ranks[start:end]:
                correct += prefix(int(rank)) + prefix(int(rank) + 1)
            for rank in ranks[start:end]:
                index = int(rank) + 1
                while index < len(tree):
                    tree[index] += 1
                    index += index & -index
        return correct / (2 * comparable) if comparable else float("nan")

    @staticmethod
    def trustworthiness(z, labels, n_neighbors):
        r"""Measure preservation of local temporal neighborhoods in latent space.

        Parameters
        ----------
        z : numpy.ndarray
            Floating latent coordinates of shape (observations, latent_features).
        labels : numpy.ndarray
            Temporal coordinates of shape (observations,) in consistent units.
        n_neighbors : int
            Positive neighborhood size. Trustworthiness requires fewer than half as
            many neighbors as observations.

        Returns
        -------
        float
            Neighborhood trustworthiness between the temporal coordinate and latent
            space.

        Notes
        -----
        Use temporal ranks r and the k nearest neighbors in the latent space. The evaluator uses k < n/2.

        .. math::

            T(k)=1-\frac{2}{nk(2n-3k-1)}\sum_i\sum_{j\in N_k^Z(i)}\max(0,r^t_{ij}-k).
        """
        n = len(labels)
        penalty = 0
        for index, point in enumerate(z):
            reference = absolute_difference(labels, labels[index])
            embedded = euclidean_distance(z, point)
            if not np.isfinite(reference).all() or not np.isfinite(embedded).all():
                return float("nan")
            reference[index] = embedded[index] = np.inf
            ranks = np.empty(n, dtype=int)
            ranks[np.argsort(reference, kind="mergesort")] = np.arange(1, n + 1)
            neighbors = np.argsort(embedded, kind="mergesort")[:n_neighbors]
            penalty += np.maximum(ranks[neighbors] - n_neighbors, 0).sum()
        return 1 - 2 * penalty / (n * n_neighbors * (2 * n - 3 * n_neighbors - 1))

    @staticmethod
    def _to_numpy(value, dtype=None):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    @staticmethod
    def _validate_points(z, ttf, failure_idx=None):
        z = RepresentationMetrics._to_numpy(z, np.float64)
        ttf = RepresentationMetrics._to_numpy(ttf, np.float64).reshape(-1)
        if z.ndim != 2:
            raise ValueError("z must have shape (N, D)")
        if z.shape[0] != ttf.size:
            raise ValueError("z and ttf must contain the same number of points")
        if failure_idx is not None:
            failure_idx = RepresentationMetrics._to_numpy(failure_idx).reshape(-1)
            if failure_idx.size != ttf.size:
                raise ValueError("failure_idx must contain one value per point")
        return z, ttf, failure_idx

    @staticmethod
    def _pair_indices(n_points, failure_idx, mode, max_pairs, seed):
        """Return exact small pair sets and bounded random samples for large ones."""
        total_pairs = n_points * (n_points - 1) // 2
        limit = total_pairs if max_pairs is None else min(total_pairs, int(max_pairs))
        if limit <= 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy()

        # Exact enumeration is useful for small sets and never exceeds the caller's
        # requested memory bound.
        if total_pairs <= limit:
            i, j = np.triu_indices(n_points, k=1)
            if mode == "intra":
                keep = failure_idx[i] == failure_idx[j]
                i, j = i[keep], j[keep]
            elif mode == "inter":
                keep = failure_idx[i] != failure_idx[j]
                i, j = i[keep], j[keep]
            return i, j

        rng = np.random.RandomState(seed)
        keys = np.empty(0, dtype=np.int64)
        for _ in range(100):
            remaining = limit - keys.size
            if remaining <= 0:
                break
            batch_size = min(max(remaining * 4, 4096), 500000)
            first = rng.randint(0, n_points, size=batch_size)
            second = rng.randint(0, n_points, size=batch_size)
            i = np.minimum(first, second)
            j = np.maximum(first, second)
            keep = i != j
            if mode == "intra":
                keep &= failure_idx[i] == failure_idx[j]
            elif mode == "inter":
                keep &= failure_idx[i] != failure_idx[j]
            new_keys = i[keep] * n_points + j[keep]
            if new_keys.size:
                keys = np.unique(np.concatenate((keys, new_keys)))
                if keys.size > limit:
                    keys = rng.choice(keys, size=limit, replace=False)
        return keys // n_points, keys % n_points

    @staticmethod
    def kruskal_stress(
        z,
        ttf,
        failure_idx=None,
        pair_mode="all",
        nonmetric=False,
        eps=1e-12,
        max_pairs=40000,
        seed=0,
    ):
        r"""Return Kruskal Stress-1 between latent and temporal distances.

        Parameters
        ----------
        z : array-like
            Floating latent vectors of shape (observations, latent_features).
        ttf : array-like
            One temporal coordinate per observation, in a consistent time or RUL
            unit.
        failure_idx : array-like or None
            One trajectory ID for each observation. Required for intra- and
            inter-trajectory comparisons. Default is ``None``.
        pair_mode : {'all', 'intra', 'inter'}
            Use all comparisons, within-trajectory comparisons or cross-trajectory
            comparisons. Default is ``'all'``.
        nonmetric : bool
            Fit monotone disparities with isotonic regression when enabled. Default
            is ``False``.
        eps : float
            Numerical stabilization constant as used by this operation. Default is
            ``1e-12``.
        max_pairs : int or None
            Positive cap on sampled pairs. None uses all eligible pairs. Default is
            ``40000``.
        seed : int or None
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``0``.

        Returns
        -------
        float
            Dimensionless Stress-1, or NaN for degenerate input.

        Notes
        -----
        Fit the disparity from temporal distances by scalar least squares or isotonic regression. The distance d is Euclidean latent distance.

        .. math::

            S=\sqrt{\frac{\sum_{ij}(d_{ij}-\hat d_{ij})^2}{\sum_{ij}d_{ij}^2+\epsilon}}.
        """
        z, ttf, failure_idx = RepresentationMetrics._validate_points(z, ttf, failure_idx)
        if pair_mode not in ("all", "intra", "inter"):
            raise ValueError("pair_mode must be 'all', 'intra', or 'inter'")
        if pair_mode != "all" and failure_idx is None:
            raise ValueError("failure_idx is required for intra/inter mode")

        i, j = RepresentationMetrics._pair_indices(z.shape[0], failure_idx, pair_mode, max_pairs, seed)
        if i.size == 0:
            return float("nan")

        latent = euclidean_distance(z[i], z[j])
        temporal = absolute_difference(ttf[i], ttf[j])
        valid = np.isfinite(latent) & np.isfinite(temporal)
        latent, temporal = latent[valid], temporal[valid]
        denominator = np.dot(latent, latent)
        if not np.isfinite(denominator):
            raise FloatingPointError("Latent distance energy overflow")
        if latent.size == 0 or denominator <= eps:
            return float("nan")

        if nonmetric:
            order = np.argsort(temporal, kind="mergesort")
            disparity = np.empty_like(latent)
            disparity[order] = IsotonicRegression(increasing=True).fit_transform(
                temporal[order], latent[order]
            )
        else:
            temporal_energy = np.dot(temporal, temporal)
            if not np.isfinite(temporal_energy):
                raise FloatingPointError("Temporal distance energy overflow")
            if temporal_energy <= eps:
                return float("nan")
            scale = np.dot(temporal, latent) / temporal_energy
            disparity = scale * temporal

        return float(np.sqrt(np.dot(latent - disparity, latent - disparity) / (denominator + eps)))

    @staticmethod
    def _empty_triplet_result():
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        triplets = {
            "i": empty_i, "j": empty_i.copy(), "k": empty_i.copy(),
            "temporal_ij": empty_f, "temporal_ik": empty_f.copy(),
            "latent_ij": empty_f.copy(), "latent_ik": empty_f.copy(),
            "temporal_margin": empty_f.copy(), "latent_margin": empty_f.copy(),
            "wrong": np.empty(0, dtype=bool), "ties": np.empty(0, dtype=bool),
        }
        errors = dict((key, value[:0]) for key, value in triplets.items() if key != "ties")
        return {
            "accuracy": float("nan"), "error": float("nan"),
            "n_triplets": 0, "tie_rate": float("nan"),
            "triplets": triplets, "errors": errors,
        }

    @staticmethod
    def triplet_accuracy(
        z,
        ttf,
        failure_idx=None,
        triplet_mode="all",
        n_triplets=100000,
        min_ttf_margin=0.25,
        prediction_tolerance=1e-12,
        seed=0,
    ):
        r"""Measure whether latent distances preserve temporal triplet ordering.

        Parameters
        ----------
        z : array-like
            Floating latent vectors of shape (observations, latent_features).
        ttf : array-like
            One temporal coordinate per observation, in a consistent time or RUL
            unit.
        failure_idx : array-like or None
            One trajectory ID for each observation. Required for intra- and
            inter-trajectory comparisons. Default is ``None``.
        triplet_mode : {'all', 'intra', 'inter'}
            Use all comparisons, within-trajectory comparisons or cross-trajectory
            comparisons. Default is ``'all'``.
        n_triplets : int
            Maximum number of temporal triplets to sample. Default is ``100000``.
        min_ttf_margin : float
            Minimum separation between the two temporal distances in a triplet, in
            target units. Default is ``0.25``.
        prediction_tolerance : float
            Absolute tolerance for ties in latent distance. Default is ``1e-12``.
        seed : int or None
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``0``.

        Returns
        -------
        dict
            Accuracy, error and tie rates, retained triplet count, and arrays
            detailing all triplets and incorrect triplets.

        Notes
        -----
        A triplet compares two distances from the same anchor. The temporal gap margin excludes nearly equal distances and the latent tolerance determines ties.

        .. math::

            A=\frac{n_{\mathrm{correct}}+\tfrac12 n_{\mathrm{ties}}}{n_{\mathrm{accepted}}}.
        """
        z, ttf, failure_idx = RepresentationMetrics._validate_points(z, ttf, failure_idx)
        if triplet_mode not in ("all", "intra", "inter"):
            raise ValueError("triplet_mode must be 'all', 'intra', or 'inter'")
        if triplet_mode != "all" and failure_idx is None:
            raise ValueError("failure_idx is required for intra/inter mode")
        if z.shape[0] < 3 or int(n_triplets) <= 0:
            return RepresentationMetrics._empty_triplet_result()

        rng = np.random.RandomState(seed)
        accepted = []
        remaining = int(n_triplets)
        for _ in range(100):
            if remaining <= 0:
                break
            batch_size = min(max(remaining * 4, 4096), 500000)
            draw = rng.randint(0, z.shape[0], size=(3, batch_size))
            i, j, k = draw
            valid = (i != j) & (i != k) & (j != k)
            if triplet_mode == "intra":
                valid &= (failure_idx[i] == failure_idx[j]) & (failure_idx[i] == failure_idx[k])
            elif triplet_mode == "inter":
                valid &= (failure_idx[i] != failure_idx[j]) & (failure_idx[i] != failure_idx[k])
            dt_ij = absolute_difference(ttf[i], ttf[j])
            dt_ik = absolute_difference(ttf[i], ttf[k])
            valid &= np.isfinite(dt_ij) & np.isfinite(dt_ik)
            valid &= np.abs(dt_ij - dt_ik) > float(min_ttf_margin)
            selected = np.flatnonzero(valid)[:remaining]
            if selected.size:
                accepted.append((i[selected], j[selected], k[selected]))
                remaining -= selected.size

        if not accepted:
            return RepresentationMetrics._empty_triplet_result()
        i = np.concatenate([item[0] for item in accepted])
        j = np.concatenate([item[1] for item in accepted])
        k = np.concatenate([item[2] for item in accepted])
        temporal_ij = absolute_difference(ttf[i], ttf[j])
        temporal_ik = absolute_difference(ttf[i], ttf[k])
        latent_ij = euclidean_distance(z[i], z[j])
        latent_ik = euclidean_distance(z[i], z[k])
        finite = np.isfinite(latent_ij) & np.isfinite(latent_ik)
        i, j, k = i[finite], j[finite], k[finite]
        temporal_ij, temporal_ik = temporal_ij[finite], temporal_ik[finite]
        latent_ij, latent_ik = latent_ij[finite], latent_ik[finite]
        if i.size == 0:
            return RepresentationMetrics._empty_triplet_result()

        target = temporal_ij < temporal_ik
        predicted = latent_ij < latent_ik
        ties = np.abs(latent_ij - latent_ik) <= float(prediction_tolerance)
        scores = (target == predicted).astype(np.float64)
        scores[ties] = 0.5
        wrong = (~ties) & (target != predicted)
        temporal_margin = temporal_ik - temporal_ij
        latent_margin = latent_ik - latent_ij
        triplets = {
            "i": i, "j": j, "k": k,
            "temporal_ij": temporal_ij, "temporal_ik": temporal_ik,
            "latent_ij": latent_ij, "latent_ik": latent_ik,
            "temporal_margin": temporal_margin, "latent_margin": latent_margin,
            "wrong": wrong, "ties": ties,
        }
        errors = {
            "i": i[wrong], "j": j[wrong], "k": k[wrong],
            "ttf_i": ttf[i[wrong]], "ttf_j": ttf[j[wrong]], "ttf_k": ttf[k[wrong]],
            "temporal_ij": temporal_ij[wrong], "temporal_ik": temporal_ik[wrong],
            "latent_ij": latent_ij[wrong], "latent_ik": latent_ik[wrong],
            "temporal_margin": temporal_margin[wrong], "latent_margin": latent_margin[wrong],
        }
        accuracy = float(scores.mean())
        return {
            "accuracy": accuracy, "error": 1.0 - accuracy,
            "n_triplets": int(scores.size), "tie_rate": float(ties.mean()),
            "triplets": triplets, "errors": errors,
        }

    @staticmethod
    def temporal_reference_stress(z, labels, trajectory_ids=None, pair_mode="all",
                                  eps=1e-12, max_pairs=40000, seed=0):
        r"""Historical visualization stress with temporal distances in the
        denominator.

        Parameters
        ----------
        z : array-like
            Floating latent vectors of shape (observations, latent_features).
        labels : array-like
            One temporal coordinate per observation, in a consistent time or RUL
            unit.
        trajectory_ids : array-like or None
            One trajectory ID for each observation. Required for intra- and
            inter-trajectory comparisons. Default is ``None``.
        pair_mode : {'all', 'intra', 'inter'}
            Use all comparisons, within-trajectory comparisons or cross-trajectory
            comparisons. Default is ``'all'``.
        eps : float
            Numerical stabilization constant as used by this operation. Default is
            ``1e-12``.
        max_pairs : int or None
            Positive cap on sampled pairs. None uses all eligible pairs. Default is
            ``40000``.
        seed : int or None
            Random seed. Pass None where supported to leave global random state
            unchanged. Default is ``0``.

        Returns
        -------
        float
            Dimensionless historical stress, or NaN when no comparison pairs exist.

        Notes
        -----
        Here d is Euclidean latent distance and t is absolute temporal separation.

        .. math::

            S=\sqrt{\frac{\sum_{ij}(a d_{ij}-t_{ij})^2}{\sum_{ij}t_{ij}^2+\epsilon}},\qquad a=\frac{\sum_{ij}d_{ij}t_{ij}}{\sum_{ij}d_{ij}^2+\epsilon}.
        """
        z, labels, trajectory_ids = RepresentationMetrics._validate_points(z, labels, trajectory_ids)

        def distances(i, j):
            return euclidean_distance(z[i], z[j]), absolute_difference(labels[i], labels[j])

        def blocks():
            if max_pairs is not None:
                i, j = RepresentationMetrics._pair_indices(len(labels), trajectory_ids, pair_mode, max_pairs, seed)
                if len(i):
                    yield distances(i, j)
                return
            for i in range(len(z) - 1):
                j = np.arange(i + 1, len(z))
                if pair_mode != "all":
                    same = trajectory_ids[j] == trajectory_ids[i]
                    j = j[same if pair_mode == "intra" else ~same]
                if len(j):
                    yield distances(np.full(len(j), i), j)

        product = latent_energy = temporal_energy = 0.
        count = 0
        for latent, temporal in blocks():
            count += len(latent)
            product += np.dot(latent, temporal)
            latent_energy += np.dot(latent, latent)
            temporal_energy += np.dot(temporal, temporal)
        if count == 0:
            return float("nan")
        if not np.isfinite([product, latent_energy, temporal_energy]).all():
            raise FloatingPointError("Pairwise distance energy overflow")
        scale = product / (latent_energy + eps)
        error = 0.
        for latent, temporal in blocks():
            residual = scale * latent - temporal
            error += np.dot(residual, residual)
        return np.sqrt(error / (temporal_energy + eps))


kruskal_stress = RepresentationMetrics.kruskal_stress
triplet_accuracy = RepresentationMetrics.triplet_accuracy
temporal_reference_stress = RepresentationMetrics.temporal_reference_stress

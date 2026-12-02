class CompositeLoss:
    @staticmethod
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


add_weighted_terms = CompositeLoss.add_weighted_terms

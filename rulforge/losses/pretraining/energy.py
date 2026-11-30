class RBMLoss:
    @staticmethod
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

    @staticmethod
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


rbm_phase_statistics = RBMLoss.rbm_phase_statistics
rbm_contrastive_divergence = RBMLoss.rbm_contrastive_divergence

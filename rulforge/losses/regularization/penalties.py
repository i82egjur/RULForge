"""Graph, parameter and weight penalties for training objectives."""
from rulforge.core.distances import euclidean_distance, squared_difference
from rulforge.losses.base import BaseLoss
from rulforge.losses.pretraining.composite import add_weighted_terms
from rulforge.losses.regression.squared_error import root_mean_square


class RegularizationPenalty:
    """Calculate regularization terms independently of the primary objective."""

    @staticmethod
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

    @staticmethod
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


graph_smoothness = RegularizationPenalty.graph_smoothness
ewc_penalty = RegularizationPenalty.ewc_penalty

"""Linear layers with Flipout perturbations and Gaussian weight posteriors."""
from rulforge.components.direct_regression.losses.posterior import flipout_kl

import torch
from torch import nn
from torch.nn import functional as F


class LinearFlipout(nn.Module):
    """Bayesian affine layer with Gaussian weights and Flipout perturbations.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    prior_std : float or torch.Tensor
        Positive standard deviation of the zero-centered weight prior. Default
        is ``1.0``.
    initial_rho : float
        Initial unconstrained scale parameter mapped through softplus. Default
        is ``-5.0``.
    """

    def __init__(self, in_features, out_features,
                 prior_std=1.0, initial_rho=-5.0):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.weight_mu = nn.Parameter(
            torch.Tensor(out_features, in_features)
        )
        self.weight_rho = nn.Parameter(
            torch.Tensor(out_features, in_features)
        )

        self.bias_mu = nn.Parameter(
            torch.Tensor(out_features)
        )
        self.bias_rho = nn.Parameter(
            torch.Tensor(out_features)
        )

        self.prior_std = prior_std
        self.initial_rho = initial_rho
        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize the learnable parameters.

        Returns
        -------
        None
            Posterior parameters are initialized in place.
        """
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.constant_(self.weight_rho, self.initial_rho)
        nn.init.zeros_(self.bias_mu)
        nn.init.constant_(self.bias_rho, self.initial_rho)

    def forward(self, x, sample=True):
        """Evaluate the affine layer with sampled or mean posterior weights.

        Parameters
        ----------
        x : torch.Tensor
            Floating inputs of shape (..., in_features).
        sample : bool
            Enable sampling in the stochastic part of the model. Default is
            ``True``.

        Returns
        -------
        torch.Tensor
            Affine values with the same leading axes as x and final width
            out_features.
        """
        if not sample:
            return F.linear(x, self.weight_mu,
                            self.bias_mu)

        weight_std = F.softplus(self.weight_rho)
        bias_std = F.softplus(self.bias_rho)

        delta_w = weight_std * torch.randn_like(
            self.weight_mu
        )
        delta_b = bias_std * torch.randn_like(
            self.bias_mu
        )

        # Signos independientes para cada ejemplo.
        sign_in = torch.empty_like(x).bernoulli_(0.5)
        sign_in = sign_in.mul(2.0).sub(1.0)

        sign_out = x.new_empty(
            x.size(0), self.weight_mu.size(0)
        ).bernoulli_(0.5)
        sign_out = sign_out.mul(2.0).sub(1.0)

        mean = F.linear(
            x, self.weight_mu, self.bias_mu
        )

        perturbation = F.linear(
            x * sign_in, delta_w, None
        ) * sign_out

        # Perturbación del sesgo.
        perturbation = perturbation + delta_b

        return mean + perturbation

    def kl_loss(self):
        """Sum the Gaussian weight-posterior KL penalties.

        Returns
        -------
        torch.Tensor
            Scalar KL divergence in nats.
        """
        return (flipout_kl(self.weight_mu, self.weight_rho, self.prior_std)
                + flipout_kl(self.bias_mu, self.bias_rho, self.prior_std))

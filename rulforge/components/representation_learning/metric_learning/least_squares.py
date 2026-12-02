"""Fit the inference-time linear readout used by conditioned dynamics."""
import torch


class LeastSquaresReadout:
    """Fit a minimum-norm affine RUL readout from a latent design matrix."""

    @staticmethod
    def fit_latent_readout(latents, targets):
        """Fit a minimum-norm least-squares readout with a separate intercept.

        Parameters
        ----------
        latents : torch.Tensor
            Floating design matrix of shape (observations, latent_features).
        targets : torch.Tensor
            Reference values aligned with the predictions.

        Returns
        -------
        tuple of torch.Tensor
            Latent weight vector and scalar intercept for min-max-scaled training
            targets.
        """

        epsilon = 2.220446049250313e-16 if targets.dtype == torch.float64 else 1.1920928955078125e-7
        minimum, span = targets.min(), targets.max() - targets.min()
        scale = (span if span.item() >= 10 * epsilon else torch.ones_like(span)).reciprocal()
        targets = (targets * scale - minimum * scale).to(latents.dtype)
        offset, target_offset = latents.mean(dim=0), targets.mean()
        # PyTorch 1.0.1 supplies the reduced SVD on CPU. The legacy LAPACK
        # least-squares backend uses the dtype epsilon as its relative rank cutoff.
        left, singular, right = torch.svd(latents - offset, some=True)
        tolerance = 2.220446049250313e-16 if latents.dtype == torch.float64 else 1.1920928955078125e-7
        keep = singular > singular[0] * tolerance
        denominator = torch.where(keep, singular, torch.ones_like(singular))
        projected = left.t().mv(targets - target_offset) * keep.to(latents.dtype)
        weight = right.mv(projected / denominator)
        return weight, target_offset - offset.dot(weight)


fit_latent_readout = LeastSquaresReadout.fit_latent_readout

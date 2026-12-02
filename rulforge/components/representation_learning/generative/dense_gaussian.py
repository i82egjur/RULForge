"""Time-distributed dense feature extraction with diagonal Gaussian outputs."""
import torch
from torch import nn

from rulforge.components.generic.layers.dense_layers import dense_layers
from rulforge.components.generic.projectors.gaussian import GaussianProjection
from rulforge.components.generic.encoders.base import BaseEncoder


class DenseVariationalEncoder(BaseEncoder):
    """Parameterize per-step diagonal Gaussian latents with dense layers.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    feature_dim : int or None
        Intermediate feature width. None uses the latent width.
    latent_dim : int
        Number of latent coordinates.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    dropout_last : bool
        Apply dropout after the last hidden layer as well.
    module_names : sequence of str or None
        Names used to register the constituent layers.
    """

    output_kind = 'logvar_sequence'
    feature_kind = 'sequence'
    def __init__(self, input_dim, hidden_dim=10, feature_dim=None, latent_dim=7,
                 dropout=0.5, dropout_last=False, module_names=("features", "mu", "logvar")):
        """See the class documentation for initialization parameters."""
        super().__init__()
        feature_dim = latent_dim if feature_dim is None else feature_dim
        layers = dense_layers(input_dim, (hidden_dim,), feature_dim, "relu", dropout)
        operations = list(layers.values()) + [nn.ReLU()]
        if dropout_last:
            operations.append(nn.Dropout(dropout))
        self.feature_size = feature_dim
        self.output_size = latent_dim
        self.feature_name, self.mean_name, self.logvar_name = module_names
        self.add_module(self.feature_name, nn.Sequential(*operations))
        self.projector = GaussianProjection(feature_dim, latent_dim, input_kind="sequence")


    def __getattr__(self, name):
        if name == self.__dict__.get("mean_name") and "projector" in self._modules:
            return self.projector.location
        if name == self.__dict__.get("logvar_name") and "projector" in self._modules:
            return self.projector.dispersion
        return super().__getattr__(name)

    def extract_features(self, x):
        """Return the intermediate sequence used by feature-based readouts.

        Parameters
        ----------
        x : torch.Tensor
            Floating input with sensor channels on the last axis.

        Returns
        -------
        torch.Tensor
            Intermediate features with the same leading axes and configured feature width.
        """
        return getattr(self, self.feature_name)(x)

    encode_features = extract_features

    def forward(self, x):
        """Compute per-observation Gaussian means and log variances.

        Parameters
        ----------
        x : torch.Tensor
            Floating tensor with feature channels on its final axis, typically
            (batch, time, features).

        Returns
        -------
        tuple of torch.Tensor
            Location and log variance, each with shape ``(*x.shape[:-1], latent_dim)``.
        """
        features = self.extract_features(x)
        return self.projector(features)

    @staticmethod
    def sample_logvar(mean, logvar):
        """Draw a reparameterized sample from a latent Gaussian.

        Parameters
        ----------
        mean : torch.Tensor
            Gaussian means of shape (..., latent).
        logvar : torch.Tensor
            Natural log variances, with the same shape and dtype as mean.

        Returns
        -------
        torch.Tensor
            Gaussian draw with the same shape, dtype and device as mean.
        """
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std


sample_logvar = DenseVariationalEncoder.sample_logvar

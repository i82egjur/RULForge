"""Time-distributed dense feature extraction with diagonal Gaussian outputs."""
import torch
from torch import nn

from rulforge.architectures.regressors.dense import dense_layers


class DenseVariationalEncoder(nn.Module):
    """Parameterize per-step diagonal Gaussian latents with dense layers.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation.
    feature_dim : int
        Width of the signal or observation vector.
    latent_dim : int
        Number of latent coordinates.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    dropout_last : bool
        Apply dropout after the last hidden layer as well.
    module_names : sequence of str or None
        Names used to register the constituent layers.
    """
    def __init__(self, input_dim, hidden_dim, feature_dim, latent_dim, dropout,
                 dropout_last, module_names):
        """See the class documentation for initialization parameters."""
        super().__init__()
        layers = dense_layers(input_dim, (hidden_dim,), feature_dim, "relu", dropout)
        operations = list(layers.values()) + [nn.ReLU()]
        if dropout_last:
            operations.append(nn.Dropout(dropout))
        self.feature_size = feature_dim
        self.output_size = latent_dim
        self.feature_name, self.mean_name, self.logvar_name = module_names
        self.add_module(self.feature_name, nn.Sequential(*operations))
        self.add_module(self.mean_name, nn.Linear(feature_dim, latent_dim))
        self.add_module(self.logvar_name, nn.Linear(feature_dim, latent_dim))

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
            Location and log variance, each with shape (*x.shape[:-1], latent_dim).
        """
        features = getattr(self, self.feature_name)(x)
        return getattr(self, self.mean_name)(features), getattr(self, self.logvar_name)(features)


def cvae_features(input_dim, latent_dim=7, encoder_hidden_dim=10, feature_dim=7, dropout=0.5):
    """Construct the dense Gaussian encoder used by the GRU readout.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    latent_dim : int
        Number of latent coordinates. Default is ``7``.
    encoder_hidden_dim : int or None
        Width of the corresponding hidden layer. Default is ``10``.
    feature_dim : int
        Width of the signal or observation vector. Default is ``7``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    """
    return DenseVariationalEncoder(input_dim, encoder_hidden_dim, feature_dim, latent_dim, dropout,
                                   True, ("network", "fc_mu", "fc_logvar"))


def corrected_cvae(input_dim, latent_dim=7, dropout=0.5, hidden_dim=10):
    """Construct the corrected dense Gaussian encoder.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    latent_dim : int
        Number of latent coordinates. Default is ``7``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    hidden_dim : int
        Width of the hidden representation. Default is ``10``.
    """
    return DenseVariationalEncoder(input_dim, hidden_dim, latent_dim, latent_dim, dropout,
                                   False, ("features", "mu", "logvar"))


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

"""Time-distributed dense reconstruction for the conditional VAE presets."""
from collections import OrderedDict

from torch import nn

from rulforge.architectures.regressors.dense import dense_layers


def cvae_mlp(latent_dim, output_dim, decoder_dims=(20, 28), dropout=0.5):
    """Construct the dense decoder used by the GRU-based variational model.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    output_dim : int
        Number of output features.
    decoder_dims : sequence of int
        Widths of successive dense layers. Default is ``(20, 28)``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    """
    layers = dense_layers(latent_dim, decoder_dims, output_dim, "relu", dropout,
                          dropout_last=False)
    return nn.Sequential(*layers.values())


def corrected_cvae_mlp(latent_dim=7, output_dim=28, dropout=0.5, hidden_dim=20):
    """Construct the dense decoder for the corrected variational model.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates. Default is ``7``.
    output_dim : int
        Number of output features. Default is ``28``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    hidden_dim : int
        Width of the hidden representation. Default is ``20``.
    """
    layers = dense_layers(latent_dim, (hidden_dim,), output_dim, "relu", dropout)
    return nn.Sequential(OrderedDict((("net", nn.Sequential(*layers.values())),)))

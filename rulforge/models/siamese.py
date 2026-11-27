"""Shared encoder and readout for paired RUL and RUL differences.

Notes
-----
**siamese**

The siamese preset uses the relational training plan. Shared encoder and
readout, trained with point RUL and an endpoint-pair difference objective.
Start with ordered floating sensor windows (windows, time, channels), grouped
by trajectory. Window pairs or tuplets retain the trajectory identity and
temporal or label gaps used by the objective. Optimize the sum of absolute
errors at both endpoints and a weighted signed-difference error for each
within-unit pair.

The default components are model=siamese, encoder=pooled_conv,
regressor=siamese_mlp. The configured loss slots are supervised=siamese_mae,
validation=siamese_mae. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.
"""
from torch import nn

from rulforge.architectures.registry import build_encoder, build_regressor, require_output

class SiameseNetwork(nn.Module):
    """Share a convolutional encoder and RUL head between two observations.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    embed_dim : int
        Width of the embedding. Default is ``128``.
    hidden_dim : int
        Width of the hidden representation. Default is ``64``.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``10``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.5``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, in_channels, embed_dim=128, hidden_dim=64, kernel_size=10,
                 dropout=0.5, feature_extractor=None, selections=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        selections = selections or {}
        self.encoder = build_encoder(
            selections.get("encoder", "pooled_conv"), input_dim=in_channels,
            feature_extractor=feature_extractor,
            defaults=("pooled_conv", dict(embed_dim=embed_dim, kernel_size=kernel_size)))
        require_output(self.encoder, "vector")
        self.regressor = build_regressor(
            selections.get("regressor", "siamese_mlp"), input_dim=self.encoder.output_size,
            input_kind="vector", prediction_kind="point_vector",
            defaults=("siamese_mlp", dict(hidden_dim=hidden_dim, dropout=dropout)))

    def embed(self, x):
        """Return the shared convolutional representation of each window.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        torch.Tensor
            Shared window embeddings of shape (batch, embed_dim).
        """
        return self.encoder(x)

    def predict_y(self, z):
        """Predict y.

        Parameters
        ----------
        z : torch.Tensor
            Endpoint embedding or embedding difference of shape (batch, embed_dim).

        Returns
        -------
        torch.Tensor
            Point RUL vector of shape (batch,).
        """
        return self.regressor(z)

    def forward(self, x1, x2):
        """Predict both endpoint RULs and the signed difference readout.

        Parameters
        ----------
        x1 : torch.Tensor
            Floating endpoint windows of shape (batch, time, channels).
        x2 : torch.Tensor
            Floating endpoint windows of shape (batch, time, channels).

        Returns
        -------
        tuple of torch.Tensor
            Endpoint RUL estimates and signed latent-difference readout, each
            (batch,).
        """
        z1, z2 = self.embed(x1), self.embed(x2)
        return self.predict_y(z1), self.predict_y(z2), self.predict_y(z1 - z2)

from rulforge.components.generic.encoder_readout import (
    _select_projector,
    _window_input,
    _with_encoder_readout,
)
from torch import nn
from rulforge.components._registry import build_encoder, build_regressor, require_output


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
                 dropout=0.5, feature_extractor=None, selections=None, *,
                 projector="original"):
        """See the class documentation for initialization parameters."""
        super().__init__()
        selections = selections or {}
        selection = selections.get("encoder", "pooled_conv")
        supplied = isinstance(selection, nn.Module)
        self.feature_extractor = feature_extractor if supplied else None
        if self.feature_extractor is not None:
            in_channels = self.feature_extractor.output_channels(in_channels)
        self.encoder = build_encoder(
            selection, input_dim=in_channels, feature_extractor=None if supplied else feature_extractor,
            defaults=("pooled_conv", dict(embed_dim=embed_dim, kernel_size=kernel_size)))
        self.encoder = _with_encoder_readout(self.encoder, _select_projector(selections, projector))
        require_output(self.encoder, "vector")
        self.regressor = build_regressor(
            selections.get("regressor", "siamese_mlp"), input_dim=self.encoder.output_size,
            input_kind="vector", prediction_kind="point_vector",
            defaults=("siamese_mlp", dict(hidden_dims=(hidden_dim,), dropout=dropout)))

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
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
        return self.encoder(_window_input(self.encoder, x))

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
        result = self.regressor(z)
        if getattr(result, "shape", None) == (z.size(0), 1):
            result = result.squeeze(-1)
        if getattr(result, "shape", None) != (z.size(0),):
            raise ValueError("Siamese regressor must produce one point RUL per endpoint or embedding difference")
        return result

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

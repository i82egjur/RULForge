from rulforge.components.generic.encoder_readout import (
    _select_projector,
    _with_encoder_readout,
)
from rulforge.components.generic.rul_model import BaseRULModel
from torch import nn
from rulforge.components._registry import build_encoder, build_regressor, require_output


class GCUTransformer(BaseRULModel):
    """Predict RUL from gated transformer features.

    Parameters
    ----------
    seq_size : int
        Number of time steps expected per sequence. Default is ``50``.
    in_chans : int
        Number of input channels. Default is ``14``.
    embed_dim : int
        Width of the embedding. Default is ``128``.
    depth : int
        Number of stacked layers or blocks. Default is ``2``.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths. Default is ``4``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    head_hidden : int or None
        Width of the corresponding hidden layer. Default is ``50``.
    head_output : int
        Width of the final embedding before the RUL readout. Default is ``10``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    max_positions : int
        Maximum supported number of positions in the encoding table. Default is
        ``1024``.
    gating_kernel : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``3``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    projector : str, mapping, torch.nn.Module, sequence or None
        Transform transformer output into a vector for the RUL head.
    """
    def __init__(self, seq_size=50, in_chans=14,
                 embed_dim=128, depth=2, num_heads=4,
                 feature_extractor=None,
                 head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3, selections=None,
                 *, projector="original"):
        super().__init__()
        selections = selections or {}
        options = dict(embed_dim=embed_dim, depth=depth, num_heads=num_heads, head_hidden=head_hidden,
                       head_output=head_output, dropout=dropout, max_positions=max_positions,
                       gating_kernel=gating_kernel)
        self.encoder = build_encoder(
            selections.get("encoder", "gated_transformer"), seq_size=seq_size, in_chans=in_chans,
            feature_extractor=feature_extractor, initialize=False,
            defaults=("gated_transformer", options))
        backbone = self.encoder
        self.encoder = _with_encoder_readout(backbone, _select_projector(selections, projector))
        require_output(self.encoder, "transformer_vector" if self.encoder is backbone else "vector")
        readout = selections.get("regressor", "linear")
        self.output1 = nn.Sequential(build_regressor(
            readout, input_dim=self.encoder.output_size, input_kind="vector", prediction_kind="point_column"))
        initialize = getattr(backbone, "_init_weights", None)
        if initialize is not None:
            if "encoder" not in selections or not isinstance(selections["encoder"], nn.Module):
                backbone.apply(initialize)
            if not isinstance(readout, nn.Module):
                self.output1.apply(initialize)

    def forward_encoder(self, x):
        """Apply the wrapped transformer blocks to gated embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Gated embeddings of shape (batch, time, embed_dim).

        Returns
        -------
        torch.Tensor
            Encoded sequence of shape (batch, time, embed_dim).
        """
        return getattr(self.encoder, "backbone", self.encoder).forward_encoder(x)

    def predict_with_representation(self, x):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        tuple
            A pair (point RUL, None), and the final representation of shape (batch,
            head_output).
        """
        latent = self.encoder(x)
        return (self.output1(latent), None), latent

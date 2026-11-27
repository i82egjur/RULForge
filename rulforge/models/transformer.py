"""Gated temporal transformer and its RUL readout.

Notes
-----
**transformer**

The transformer preset uses the supervised training plan. A gated
temporal/channel transformer provides the vector for a point readout. Exact
paper configuration is unresolved. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Fit the gated encoder and
point prediction head jointly by MSE.

The default components are model=gated_transformer, regressor=linear,
encoder=gated_transformer. The configured loss slots are supervised=mse,
validation=rmse. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.
"""
from torch import nn

from rulforge.architectures.registry import build_encoder, build_regressor, require_output


class GCU_Transformer(nn.Module):
    """Predict RUL from gated transformer features.

    Parameters
    ----------
    seq_size : int
        Number of time steps expected per sequence. Default is ``50``.
    patch_size : int
        Legacy patch option retained in the constructor. Feature extraction
        uses its own patch size. Default is ``10``.
    in_chans : int
        Number of input channels. Default is ``14``.
    embed_dim : int
        Width of the embedding. Default is ``128``.
    depth : int
        Number of stacked layers or blocks. Default is ``2``.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths. Default is ``4``.
    decoder_embed_dim : int
        Legacy decoder setting accepted by the constructor for compatibility.
        Default is ``50``.
    decoder_depth : int
        Legacy decoder setting accepted by the constructor for compatibility.
        Default is ``8``.
    decoder_num_heads : int
        Legacy decoder setting accepted by the constructor for compatibility.
        Default is ``4``.
    norm_layer : callable
        Legacy normalization factory. Active blocks use their own layer
        normalization. Default is ``nn.LayerNorm``.
    batch_size : int
        Legacy constructor option. The forward pass uses the input batch size.
        Default is ``20``.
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
    """
    def __init__(self, seq_size=50, patch_size=10, in_chans=14,
                 embed_dim=128, depth=2, num_heads=4,
                 decoder_embed_dim=50, decoder_depth=8, decoder_num_heads=4,
                 norm_layer=nn.LayerNorm, batch_size=20, feature_extractor=None,
                 head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3, selections=None):
        """Initialize the GCU Transformer component.

        Parameters
        ----------
        seq_size : int
            Number of time steps expected per sequence. Default is ``50``.
        patch_size : int
            Legacy patch option retained in the constructor. Feature extraction
            uses its own patch size. Default is ``10``.
        in_chans : int
            Number of input channels. Default is ``14``.
        embed_dim : int
            Width of the embedding. Default is ``128``.
        depth : int
            Number of stacked layers or blocks. Default is ``2``.
        num_heads : int
            Positive number of attention heads. Equal-width head splits require
            divisible embedding widths. Default is ``4``.
        decoder_embed_dim : int
            Legacy decoder setting accepted by the constructor for compatibility.
            Default is ``50``.
        decoder_depth : int
            Legacy decoder setting accepted by the constructor for compatibility.
            Default is ``8``.
        decoder_num_heads : int
            Legacy decoder setting accepted by the constructor for compatibility.
            Default is ``4``.
        norm_layer : callable
            Legacy normalization factory. Active blocks use their own layer
            normalization. Default is ``nn.LayerNorm``.
        batch_size : int
            Legacy constructor option. The forward pass uses the input batch size.
            Default is ``20``.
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
        """
        super().__init__()
        selections = selections or {}
        options = dict(patch_size=patch_size, embed_dim=embed_dim, depth=depth,
                       num_heads=num_heads, decoder_embed_dim=decoder_embed_dim,
                       decoder_depth=decoder_depth, decoder_num_heads=decoder_num_heads,
                       norm_layer=norm_layer, batch_size=batch_size, head_hidden=head_hidden,
                       head_output=head_output, dropout=dropout, max_positions=max_positions,
                       gating_kernel=gating_kernel)
        self.encoder = build_encoder(
            selections.get("encoder", "gated_transformer"), seq_size=seq_size, in_chans=in_chans,
            feature_extractor=feature_extractor, initialize=False,
            defaults=("gated_transformer", options))
        require_output(self.encoder, "transformer_vector")
        self.output1 = nn.Sequential(build_regressor(
            selections.get("regressor", "linear"), input_dim=self.encoder.output_size,
            input_kind="vector", prediction_kind="point_column"))
        self.apply(self.encoder._init_weights)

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
        return self.encoder.forward_encoder(x)

    def forward(self, x):
        """Predict RUL from the gated transformer representation.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        tuple
            Normalized point predictions of shape (batch, 1), followed by a legacy
            None placeholder.
        """
        return self.predict_with_representation(x)[0]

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

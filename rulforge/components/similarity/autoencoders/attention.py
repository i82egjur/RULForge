from torch import nn
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components._registry import (
    build_decoder,
    build_encoder,
    build_regressor,
    require_output,
)


class SMSAE(nn.Module):
    """Learn a supervised health indicator with a self-attention autoencoder.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, input_dim, hidden_dims, num_heads, dropout=0.2, feature_extractor=None,
                 selections=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.input_dim = input_dim
        selections = selections or {}
        options = dict(hidden_dims=hidden_dims, num_heads=num_heads, dropout=dropout)
        self.encoder_layers = build_encoder(
            selections.get("encoder", "similarity_attention"), input_dim=input_dim,
            defaults=("similarity_attention", options))
        require_output(self.encoder_layers, "masked_sequence")
        projector = selections.get("projector", "original")
        self.projector = None if projector in (None, "original") else ProjectorPipeline(
            projector, input_kind="masked_sequence", input_size=self.encoder_layers.output_size,
            source=type(self.encoder_layers).__name__)
        if self.projector is not None and self.projector.output_kind != "masked_sequence":
            raise ValueError("Similarity projector must preserve a masked sequence for health supervision")
        width = self.encoder_layers.output_size if self.projector is None else self.projector.output_size
        self.latent_proj = build_regressor(
            selections.get("regressor", "masked_linear"), input_dim=width,
            input_kind="masked_sequence", prediction_kind="health_sequence")
        self.output_size = 1
        self.decoder_layers = build_decoder(
            selections.get("decoder", "similarity_attention"), input_kind="masked_sequence",
            latent_dim=self.output_size, output_dim=input_dim, output_kind="sensor_sequence",
            defaults=("similarity_attention", options))

    def forward(self, x, mask=None, return_context=False):
        """Reconstruct the sequence and estimate its supervised health indicator.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time), with true for retained
            observations. Default is ``None``.
        return_context : bool
            Include the intermediate tensors required by the training objective.
            Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Reconstruction (batch, time, features) and indicator (batch, time, 1).
            Context mode also includes the effective signal and optional
            kept-position mask.
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
            if mask is not None:
                mask = self.feature_extractor.patch_end_values(mask)
        encoded = self.encoder_layers(x, mask)
        if self.projector is not None:
            encoded = self.projector(encoded)
        indicator = self.latent_proj(encoded)
        if getattr(indicator, "shape", None) != (*x.shape[:2], 1):
            raise ValueError("Similarity regressor {} must return one health indicator per time step".format(
                type(self.latent_proj).__name__))
        reconstruction = self.decoder_layers(indicator, mask)
        if getattr(reconstruction, "shape", None) != x.shape:
            raise ValueError("Similarity decoder {} must reconstruct effective sensor windows of shape {}".format(
                type(self.decoder_layers).__name__, tuple(x.shape)))
        return (reconstruction, indicator, x, mask) if return_context else (reconstruction, indicator)

    @staticmethod
    def make_hidden_dims(input_dim: int,
                         min_dim: int = 2,
                         reduction_factor: float = 2.0):
        """Generate progressively smaller hidden widths for the similarity
        autoencoder.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        min_dim : int
            Minimum desired width of the hidden layout. Default is ``2``.
        reduction_factor : float
            Factor greater than one dividing the width at each step. Default is
            ``2.0``.

        Returns
        -------
        list of int
            Hidden widths in descending order.
        """
        dims = []
        curr = input_dim
        while True:
            nxt = max(min_dim, int(curr / reduction_factor))
            if nxt >= curr or curr <= min_dim:
                break
            dims.append(nxt)
            curr = nxt
        return dims

    @staticmethod
    def pick_num_heads(embed_dim: int,
                       max_heads: int = 4) -> int:
        """Select the largest head count that divides the embedding width.

        Parameters
        ----------
        embed_dim : int
            Width of the embedding.
        max_heads : int
            Maximum number of heads to consider. Default is ``4``.

        Returns
        -------
        int
            Largest valid divisor of the embedding width within the configured maximum.
        """
        for h in range(max_heads, 0, -1):
            if embed_dim % h == 0:
                return h
        return 1


make_hidden_dims = SMSAE.make_hidden_dims
pick_num_heads = SMSAE.pick_num_heads

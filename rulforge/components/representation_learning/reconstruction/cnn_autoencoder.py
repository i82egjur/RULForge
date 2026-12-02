import torch.nn as nn
from rulforge.components.generic.encoder_readout import (
    _select_projector,
    _window_input,
    _with_encoder_readout,
)
from rulforge.components._registry import (
    DECODERS,
    _constructor,
    _entry,
    build_decoder,
    build_encoder,
    require_output,
)


class AutoencoderPretraining(nn.Module):
    """Share a CNN encoder across reconstruction and optional domain
    discrimination.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    seq_len : int
        Number of time steps expected per sequence.
    num_layers : int
        Number of stacked layers or blocks.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    base_filters : int
        Width of the convolutional channel dimension.
    latent_dim : int
        Number of latent coordinates.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    domain_tradeoff : float
        Weight on the optional domain classification loss.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    projector : str, mapping, torch.nn.Module, sequence or None
        Transform the default reconstruction encoder output before the decoder.
    reconstruction_encoder : torch.nn.Module or None
        Inherit a compatible encoder when supplied.
    """
    def __init__(
        self,
        in_channels,
        seq_len,
        num_layers,
        kernel_size,
        base_filters,
        latent_dim,
        dropout,
        domain_tradeoff,
        feature_extractor=None,
        selections=None,
        *, projector="original", reconstruction_encoder=None,
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()


        self.feature_extractor = feature_extractor
        self.fd = feature_extractor is not None
        if self.fd:
            seq_len, in_channels = feature_extractor.output_shape(seq_len, in_channels)
        self.norm = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(in_channels)


        self.in_channels = in_channels
        self.seq_len = seq_len
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.base_filters = base_filters
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.domain_tradeoff = domain_tradeoff


        selections = selections or {}
        options = dict(base_filters=base_filters, kernel_size=kernel_size,
                       num_layers=num_layers, dropout=dropout)
        if reconstruction_encoder is None:
            encoder = build_encoder(
                selections.get("encoder", "convolutional"), in_channels=in_channels, seq_len=seq_len,
                defaults=("convolutional", dict(options, latent_dim=latent_dim, norm_outputs=True)))
            reconstruction_encoder = _with_encoder_readout(encoder, _select_projector(selections, projector))
        self.encoder = reconstruction_encoder
        decoder = selections.get("decoder", "convolutional")
        if isinstance(decoder, nn.Module):
            kind = getattr(decoder, "input_kind", "vector")
            output = getattr(decoder, "output_kind", "channel_first_window")
        else:
            _, entry = _entry(DECODERS, decoder)
            kind = entry[1]
            output = _constructor(entry[0]).output_kind
        self._decode_features = (kind != self.encoder.output_kind
                                 and kind == getattr(self.encoder, "feature_kind", None)
                                 and callable(getattr(self.encoder, "encode_features", None)))
        if not self._decode_features:
            require_output(self.encoder, kind)
        width = self.encoder.feature_size if self._decode_features else self.encoder.output_size
        if output not in ("channel_first_window", "sensor_window", "sensor_sequence") or kind == "masked_sequence":
            raise ValueError("Paired CNN reconstruction decoder must reconstruct sensor windows from a single encoded input")
        self._decoder_channels_first = output == "channel_first_window"
        geometry = {"in_channels" if self._decoder_channels_first else "output_dim": in_channels}
        if output != "sensor_sequence" or isinstance(decoder, nn.Module):
            geometry["seq_len"] = seq_len
        self.decoder = build_decoder(
            decoder, input_kind=kind, output_kind=output, latent_dim=width,
            defaults=("convolutional", options), **geometry)
        self.domain_disc = None

    def forward(self, inputs, return_context=False):
        """Reconstruct the input window from the convolutional code.

        Parameters
        ----------
        inputs : torch.Tensor
            Raw floating windows of shape (batch, time, channels) with an attached
            extractor. Without one, time-major and channel-first layouts are
            accepted.
        return_context : bool
            Include the intermediate tensors required by the training objective.
            Default is ``False``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Reconstruction (batch, channels, time), optionally the effective
            channel-first input and latent code (batch, latent_dim).
        """
        target = self._format_data(inputs)
        signal = _window_input(self.encoder, target)
        encode = self.encoder.encode_features if self._decode_features else self.encoder
        latent_code = encode(signal)
        outputs = self.decoder(latent_code)
        if self._decoder_channels_first:
            target = target.transpose(1, 2)
        if getattr(outputs, "shape", None) != target.shape:
            raise ValueError("Paired CNN reconstruction decoder {} must reconstruct sensor windows of shape {}".format(
                type(self.decoder).__name__, tuple(target.shape)))
        if return_context:
            return outputs, target, latent_code
        return outputs

    def _format_data(self, inputs):
        if self.feature_extractor is not None:
            return self.norm(self.feature_extractor(inputs))
        if (tuple(inputs.shape[1:]) != (self.seq_len, self.in_channels)
                and tuple(inputs.shape[1:]) == (self.in_channels, self.seq_len)):
            inputs = inputs.transpose(1, 2)
        return inputs

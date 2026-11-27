# -*- coding: utf-8 -*-
"""Convolutional autoencoder used for paired pretraining."""
import torch.nn as nn

from rulforge.architectures.registry import build_decoder, build_encoder, require_output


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
        self.encoder = build_encoder(
            selections.get("encoder", "convolutional"), in_channels=in_channels, seq_len=seq_len,
            defaults=("convolutional", dict(options, latent_dim=latent_dim, norm_outputs=True)))
        require_output(self.encoder, "vector")
        self.decoder = build_decoder(
            selections.get("decoder", "convolutional"), input_kind="vector",
            in_channels=in_channels, seq_len=seq_len, latent_dim=self.encoder.output_size,
            defaults=("convolutional", options))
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
        inputs = self._format_data(inputs)
        latent_code = self.encoder(inputs)
        outputs = self.decoder(latent_code)
        if return_context:
            return outputs, inputs, latent_code
        return outputs

    def _format_data(self, inputs):
        if self.feature_extractor is not None:
            return self.norm(self.feature_extractor(inputs)).transpose(1, 2).contiguous()
        if inputs.shape[1] != self.in_channels:
            inputs = inputs.transpose(1, 2)
        return inputs

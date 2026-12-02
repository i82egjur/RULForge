import torch.nn as nn
import torch
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.feature_sequential import FeatureSequential
from rulforge.components.generic.projectors.dense_layer import DenseProjection
from rulforge.components.generic.encoders.attention.transformer.components.encoder import Encoder
from rulforge.components.generic.encoders.attention.transformer.components.gating import Gating
from rulforge.components.generic.encoders.attention.transformer.components.positional_encoding import FixedPositionalEncoding


class GatedTransformerEncoder(BaseEncoder):
    """Encode sensor sequences using convolutional gating and temporal
    self-attention.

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
    """

    output_kind = 'transformer_vector'
    def __init__(self, seq_size=50, in_chans=14,
                 embed_dim=128, depth=2, num_heads=4,
                 feature_extractor=None,
                 head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3):
        """See the class documentation for initialization parameters."""
        super().__init__()


        self.feature_extractor = feature_extractor
        input_size = in_chans
        if feature_extractor is not None:
            input_size = feature_extractor.output_channels(in_chans)

        in_chans = input_size
        if feature_extractor is not None:
            seq_size = feature_extractor.output_length(seq_size)

        if embed_dim % 2 or not 1 <= num_heads <= embed_dim:
            raise ValueError("Transformer positional encoding requires an even embed_dim and valid num_heads")
        if seq_size > max_positions or gating_kernel % 2 == 0:
            raise ValueError("Transformer requires enough positions and an odd gating kernel")
        self.seq_size = seq_size
        self.embed_dim = embed_dim
        self.input_size = in_chans


        self.norm = nn.LayerNorm(in_chans)

        self.fd = feature_extractor is not None

        self.feature_kind = "sequence"
        self.feature_size = embed_dim
        self.seq_tf = DenseProjection(
            seq_size * embed_dim, head_output, (head_hidden,), dropout=dropout,
            inplace=True, output_activation="relu", output_dropout=dropout,
        )

        self.gating = Gating(in_chans, embed_dim, seq_size, gating_kernel)
        self.RULPositionalEncoder = FixedPositionalEncoding(embed_dim, max_len=max_positions, dropout=dropout)

        self.encoder_block = FeatureSequential(
            Encoder(depth, num_heads, embed_dim // num_heads, embed_dim // num_heads,
                    embed_dim, embed_dim // 2, dropout=dropout),
            nn.Linear(embed_dim, embed_dim), feature_end=1,
        )
        self.output_size = head_output
    def initialize_weights(self):
        #w = self.patch_embed.proj.weight.data
        #torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        #torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        """Initialize the network weights.

        Returns
        -------
        None
            Encoder parameters are initialized in place.
        """
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_encoder(self, x):
        """Apply positional encoding and transformer blocks to gated embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Gated embeddings of shape (batch, time, embed_dim).

        Returns
        -------
        torch.Tensor
            Encoded sequence of shape (batch, time, embed_dim).
        """
        x = self.RULPositionalEncoder(x.transpose(1,2))
        enc_x = self.encoder_block(x)
        return enc_x


    def _gate_inputs(self, seq):
        if self.fd:
            seq = self.norm(self.feature_extractor(seq))
        return self.gating(seq)

    def encode_features(self, seq):
        """Return the full Transformer sequence before the output projections.

        Parameters
        ----------
        seq : torch.Tensor
            Floating input of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Transformer sequence before vector projection.
        """
        x = self.RULPositionalEncoder(self._gate_inputs(seq).transpose(1, 2))
        return self.encoder_block.encode_features(x)

    def forward(self, seq):
        """Return the gated sensor-window embedding.

        Parameters
        ----------
        seq : torch.Tensor
            Floating signal windows of shape (batch, time, channels), extracted and
            normalized if configured.

        Returns
        -------
        torch.Tensor
            Window embeddings of shape (batch, head_output).
        """
        latent = self.forward_encoder(self._gate_inputs(seq))
        return self.seq_tf(latent.reshape(-1, self.seq_size * self.embed_dim))

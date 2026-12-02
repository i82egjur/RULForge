"""Recurrent encoders for diagonal Gaussian latents and temporal diffusion."""
from torch import nn

from rulforge.components.generic.projectors.last_step import LastStep
from rulforge.components.generic.projectors.gaussian import GaussianProjection
from rulforge.components.generic.projectors import SelfAttentionPooling
from rulforge.components.generic.encoders.base import BaseEncoder
from rulforge.components.generic.layers.native_lstm import native_lstm


class ProbabilisticLSTM(BaseEncoder):
    """Predict Gaussian location and either diagonal scale or diffusion.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    seq_len : int
        Number of time steps expected per sequence.
    num_layers_1_lstm : int
        Size of the corresponding recurrent stack. Default is ``3``.
    num_hidden_1_lstm : int
        Width of the first recurrent block. Default is ``32``.
    num_hidden2_lstm : int
        Width of the second recurrent block. Default is ``32``.
    attention_size : int
        Hidden width of the corresponding attention scorer. Default is ``4``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    precomputed_features : bool
        Use features supplied by the caller rather than applying the default
        feature extraction path. Default is ``False``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    attention : bool
        Use an attention-pooled recurrent state in place of the last time step.
        Default is ``False``.
    diffusion : bool
        Output a positive diffusion coefficient in place of a Gaussian scale.
        Default is ``False``.
    """

    output_kind = 'normal'
    feature_kind = 'lstm_state'
    bidirectional = False

    def __init__(self, input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=32,
                 num_hidden2_lstm=32, attention_size=4, dropout=0.2,
                 precomputed_features=False, feature_extractor=None,
                 attention=False, diffusion=False):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        self.fd = feature_extractor is not None
        self.input_size = feature_extractor.output_channels(input_dim) if self.fd else input_dim
        self.seq_len = (feature_extractor.output_length(seq_len)
                        if self.fd and seq_len is not None else seq_len)
        self.feature_size = num_hidden_1_lstm
        self.output_size = num_hidden2_lstm
        self.norm = nn.LayerNorm(self.input_size)
        self.precomputed_features = precomputed_features
        self.min_sigma = 1e-4
        self.diffusion = diffusion
        self.output_kind = "diffusion" if diffusion else "normal"
        self.scale_head_name = "beta_head" if diffusion else "log_sigma_head"
        self.lstm1 = native_lstm(self.input_size, num_hidden_1_lstm, num_layers_1_lstm, dropout)
        self.aggregator = LastStep()
        self.attention = None
        if attention:
            self.attention = SelfAttentionPooling(num_hidden_1_lstm, attention_size)
        self.projector = GaussianProjection(
            num_hidden_1_lstm, num_hidden2_lstm, "diffusion" if diffusion else "scale",
            min_sigma=self.min_sigma, spectral=attention,
        )

    @property
    def proj_head(self):
        """Return the spectral affine used after attention pooling."""
        return self.projector.pre_projection

    @property
    def mu_head(self):
        """Return the latent location affine."""
        return self.projector.location

    @property
    def log_sigma_head(self):
        """Return the Gaussian log-scale affine."""
        if self.diffusion:
            raise AttributeError("Diffusion encoders have a beta_head")
        return self.projector.dispersion

    @property
    def beta_head(self):
        """Return the diffusion coefficient affine before softplus."""
        if not self.diffusion:
            raise AttributeError("Gaussian encoders have a log_sigma_head")
        return self.projector.dispersion


    def format_input(self, x):
        """Prepare the sensor input for encoding.

        Parameters
        ----------
        x : torch.Tensor
            Floating windows of shape (batch, time, channels). This encoder applies
            and normalizes extracted features when configured.

        Returns
        -------
        torch.Tensor
            Model input in (batch, effective_time, effective_channels), normalized
            after extraction or for precomputed features.
        """
        if self.fd:
            x = self.feature_extractor(x)
        return self.norm(x) if self.fd or self.precomputed_features else x

    def encode_features(self, x):
        """Return the full recurrent sequence and layer states.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels).

        Returns
        -------
        tuple
            Batch-first sequence and hidden/cell states of the first recurrent stage.
        """
        return self.encode_prepared(self.format_input(x))

    def encode_prepared(self, x):
        """Run recurrence on a window already prepared by format_input.

        Parameters
        ----------
        x : torch.Tensor
            Prepared input shaped (batch, time, input_size).

        Returns
        -------
        tuple
            Batch-first sequence and hidden/cell states of the first recurrent stage.
        """
        if x.size(-1) != self.input_size:
            raise ValueError("Expected {} input channels, received {}".format(self.input_size, x.size(-1)))
        return self.lstm1(x)

    def forward(self, x, return_target=False):
        """Encode windows into Gaussian latent locations and scale or diffusion
        parameters.

        Parameters
        ----------
        x : torch.Tensor
            Floating windows of shape (batch, time, channels). This encoder applies
            and normalizes extracted features when configured.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Location and diagonal standard deviation or diffusion coefficient, both
            (batch, latent), plus the effective input when requested.

        Notes
        -----
        The Gaussian scale is exp(clamped log scale) plus 1e-4. In diffusion mode
        the coefficient uses softplus. For a time gap, variance grows with the
        square of the diffusion coefficient times the gap.
        """
        x = self.format_input(x)
        encoded = self.encode_prepared(x)
        if self.attention is None:
            hidden = self.aggregator(encoded)
        else:
            hidden = self.attention(encoded)[0].squeeze(1)
        location, scale = self.projector(hidden)
        return (location, scale, x) if return_target else (location, scale)

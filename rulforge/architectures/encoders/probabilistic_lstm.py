"""Recurrent encoders for diagonal Gaussian latents and temporal diffusion."""
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm

from rulforge.architectures.components.attention import SelfAttentionPooling


class ProbabilisticLSTM(nn.Module):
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
    num_layers2_lstm : int
        Legacy option retained for compatibility. The encoder uses one LSTM
        stack and two affine heads. Default is ``1``.
    attention_size : int
        Hidden width of the corresponding attention scorer. Default is ``4``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    precomputed_features : bool
        Use features supplied by the caller rather than applying the default
        feature extraction path. Default is ``False``.
    patch_size : int
        Stored legacy patch size. An attached extractor determines the
        effective geometry. Default is ``64``.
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

    def __init__(self, input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=32,
                 num_hidden2_lstm=32, num_layers2_lstm=1, attention_size=4, dropout=0.2,
                 precomputed_features=False, patch_size=64, feature_extractor=None,
                 attention=False, diffusion=False):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        self.fd = feature_extractor is not None
        self.input_size = feature_extractor.output_channels(input_dim) if self.fd else input_dim
        self.seq_len = (feature_extractor.output_length(seq_len)
                        if self.fd and seq_len is not None else seq_len)
        self.output_size = num_hidden2_lstm
        self.norm = nn.LayerNorm(self.input_size)
        self.precomputed_features = precomputed_features
        self.patch_size = patch_size
        self.min_sigma = 1e-4
        self.diffusion = diffusion
        self.scale_head_name = "beta_head" if diffusion else "log_sigma_head"
        self.lstm1 = nn.LSTM(self.input_size, num_hidden_1_lstm, num_layers_1_lstm,
                             batch_first=True, dropout=dropout if num_layers_1_lstm > 1 else 0.)
        self.attention = None
        if attention:
            self.attention = SelfAttentionPooling(num_hidden_1_lstm, attention_size)
            self.proj_head = spectral_norm(nn.Linear(num_hidden_1_lstm, num_hidden_1_lstm))
        self.mu_head = nn.Linear(num_hidden_1_lstm, num_hidden2_lstm)
        setattr(self, self.scale_head_name, nn.Linear(num_hidden_1_lstm, num_hidden2_lstm))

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

    def _scale(self, raw):
        if self.diffusion:
            return F.softplus(raw)
        return raw.clamp(min=-10., max=5.).exp() + self.min_sigma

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
        if x.size(-1) != self.input_size:
            raise ValueError("Expected {} input channels, received {}".format(self.input_size, x.size(-1)))
        output, _ = self.lstm1(x)
        if self.attention is None:
            hidden = output[:, -1, :]
        else:
            hidden = self.proj_head(self.attention(output)[0].squeeze(1))
        location = self.mu_head(hidden)
        scale = self._scale(getattr(self, self.scale_head_name)(hidden))
        return (location, scale, x) if return_target else (location, scale)


def diffusion_lstm(input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=64,
                   num_hidden2_lstm=4, num_layers2_lstm=1, attention_size=4, dropout=0.1,
                   precomputed_features=False, patch_size=64, feature_extractor=None):
    """Construct the attention-pooled recurrent diffusion encoder.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    seq_len : int
        Number of time steps expected per sequence.
    num_layers_1_lstm : int
        Size of the corresponding recurrent stack. Default is ``3``.
    num_hidden_1_lstm : int
        Width of the first recurrent block. Default is ``64``.
    num_hidden2_lstm : int
        Width of the second recurrent block. Default is ``4``.
    num_layers2_lstm : int
        Size of the corresponding recurrent stack. Default is ``1``.
    attention_size : int
        Hidden width of the corresponding attention scorer. Default is ``4``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    precomputed_features : bool
        Use features supplied by the caller rather than applying the default
        feature extraction path. Default is ``False``.
    patch_size : int
        Number of input time steps in a patch. Default is ``64``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.

    Returns
    -------
    ProbabilisticLSTM
        Recurrent encoder emitting location and positive diffusion
        coefficients.
    """
    return ProbabilisticLSTM(input_dim, seq_len, num_layers_1_lstm, num_hidden_1_lstm,
                            num_hidden2_lstm, num_layers2_lstm, attention_size, dropout,
                            precomputed_features, patch_size, feature_extractor,
                            attention=True, diffusion=True)


def gaussian_lstm(input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=32,
                     num_hidden2_lstm=32, num_layers2_lstm=1, attention_size=4, dropout=0.2,
                     precomputed_features=False, patch_size=64, feature_extractor=None,
                     attention=False):
    """Construct a recurrent encoder with Gaussian location and scale outputs.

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
    num_layers2_lstm : int
        Size of the corresponding recurrent stack. Default is ``1``.
    attention_size : int
        Hidden width of the corresponding attention scorer. Default is ``4``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    precomputed_features : bool
        Use features supplied by the caller rather than applying the default
        feature extraction path. Default is ``False``.
    patch_size : int
        Number of input time steps in a patch. Default is ``64``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    attention : bool
        Use an attention-pooled recurrent state in place of the last time step.
        Default is ``False``.

    Returns
    -------
    ProbabilisticLSTM
        Recurrent encoder emitting location and positive diagonal Gaussian
        scales.
    """
    return ProbabilisticLSTM(input_dim, seq_len, num_layers_1_lstm, num_hidden_1_lstm,
                            num_hidden2_lstm, num_layers2_lstm, attention_size, dropout,
                            precomputed_features, patch_size, feature_extractor, attention)

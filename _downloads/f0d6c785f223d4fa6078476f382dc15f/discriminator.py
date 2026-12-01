"""Recurrent discriminator for conditional RUL generation."""
from torch import nn

from rulforge.components._registry import build_encoder, build_regressor, require_output
from rulforge.components.generic.encoder_readout import _with_encoder_readout


class RULDiscriminator(nn.Module):
    """Encode a feature window and produce point or evidential RUL.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_sizes : sequence of int or None
        Widths of successive hidden layers. Default is ``(30, 10)``.
    evidential : bool
        Use a Normal–Inverse-Gamma readout when true and a point readout
        otherwise. Default is ``False``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.0``.
    channels_first : bool
        Use (batch, channels, time) for the component's external signal layout
        when true. Default is ``True``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    encoder : str or mapping or None
        Registered compatible encoder selection. None uses the model default.
        Default is ``None``.
    regressor : str or mapping or None
        Registered scalar regressor selection. A mapping may include name and
        hyperparameters. None uses the model default. Default is ``None``.
    projector : str, mapping, torch.nn.Module, sequence or None
        Transform encoder features into the vector required by the discriminator head.
    """
    def __init__(self, input_dim, hidden_sizes=(30, 10), evidential=False,
                 dropout=0.0, channels_first=True, feature_extractor=None, encoder=None, regressor=None,
                 projector="original"):
        """See the class documentation for initialization parameters."""
        super(RULDiscriminator, self).__init__()
        self.channels_first = channels_first
        self.evidential = evidential
        self.feature_extractor = feature_extractor
        self.feature_dim = input_dim
        if feature_extractor is not None:
            self.feature_dim = feature_extractor.output_channels(input_dim)
        self.norm = nn.LayerNorm(self.feature_dim) if feature_extractor is not None else None
        # Encoder input is already in features, including synthetic windows.
        self.encoder = build_encoder(
            encoder or "stacked_lstm", input_dim=self.feature_dim, feature_extractor=None,
            defaults=("stacked_lstm", dict(hidden_sizes=hidden_sizes, dropout=dropout,
                                          normalize=False, dropout_last=True)))
        self.encoder = _with_encoder_readout(self.encoder, projector)
        require_output(self.encoder, "vector")
        prediction_kind = "evidential" if evidential else "point_column"
        name = "evidential" if evidential else "sigmoid_linear"
        self.head = build_regressor(regressor or name, input_dim=self.encoder.output_size,
                                    input_kind="vector", prediction_kind=prediction_kind)

    def input_layout(self, x):
        """Convert time-major sensor windows to the configured discriminator layout.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences in (batch, channels, time) layout when
            channels_first is true, otherwise (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Prepared time-major tensor of shape (batch, time, channels).
        """
        return x.transpose(1, 2).contiguous() if self.channels_first else x

    def _prepare_input(self, x, extracted):
        x = self.input_layout(x)
        if self.feature_extractor is not None and not extracted:
            x = self.feature_extractor(x)
        return x

    def _encode(self, x):
        if self.norm is not None:
            x = self.norm(x)
        if getattr(self.encoder, "input_layout", None) == "channel_first":
            x = x.transpose(1, 2).contiguous()
        return self.encoder(x)

    def features(self, x, extracted=False):
        """Encode a real or generated window into the discriminator's hidden
        features.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences in (batch, channels, time) layout when
            channels_first is true, otherwise (batch, time, channels).
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.

        Returns
        -------
        torch.Tensor
            Discriminator representation of shape (batch, hidden_features).
        """
        return self._encode(self._prepare_input(x, extracted))

    def forward(self, x, return_features=False, extracted=False, return_input=False):
        """Predict point RUL or evidential parameters and optionally expose features.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences in (batch, channels, time) layout when
            channels_first is true, otherwise (batch, time, channels).
        return_features : bool
            Include the representation used by the readout. Default is ``False``.
        extracted : bool
            Treat the input as already feature-extracted and skip the extractor.
            Default is ``False``.
        return_input : bool
            Include the effective input after any feature extraction. Default is
            ``False``.

        Returns
        -------
        torch.Tensor or tuple
            Point estimates (batch, 1) or four NIG parameters of that shape.
            Optional outputs include the hidden representation and prepared input.
        """
        sequence = self._prepare_input(x, extracted)
        h = self._encode(sequence)
        result = self.head(h)
        if return_input:
            prepared = sequence.transpose(1, 2) if self.channels_first else sequence
            return result, h, prepared
        return (result, h) if return_features else result

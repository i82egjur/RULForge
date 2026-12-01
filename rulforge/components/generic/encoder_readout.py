from torch import nn
from rulforge.components.generic.projectors import GaussianProjection, ProjectorPipeline
from rulforge.components._registry import require_output


class _EncoderReadout(nn.Module):
    """Use the raw feature boundary for an explicit projector selection."""

    def __init__(self, encoder, projector, *, raw=True):
        super().__init__()
        self.backbone = encoder
        self.input_layout = getattr(encoder, "input_layout", "time_major")
        self._split = split = raw and callable(getattr(encoder, "encode_features", None))
        names = ("feature_kind", "feature_size") if split else ("output_kind", "output_size")
        self.feature_kind, self.feature_size = (getattr(encoder, name, None) for name in names)
        self.projector = ProjectorPipeline(
            projector, input_kind=self.feature_kind, input_size=self.feature_size,
            source=type(encoder).__name__, bidirectional=getattr(encoder, "bidirectional", None))
        self.output_kind, self.output_size = self.projector.output_kind, self.projector.output_size

    def encode_features(self, x):
        """Expose the representation at the encoder's raw feature boundary."""
        return self.backbone.encode_features(x) if self._split else self.backbone(x)

    def readout(self, encoded):
        """Apply the projector to an existing encoded representation."""
        return self.projector(encoded)

    def forward(self, x, return_target=False):
        if return_target and self._split and hasattr(self.backbone, "encode_prepared"):
            x = self.backbone.format_input(x)
            encoded = self.backbone.encode_prepared(x)
        else:
            encoded = self.encode_features(x)
        result = self.readout(encoded)
        if return_target:
            return (*result, x) if isinstance(result, tuple) else (result, x)
        return result

    @staticmethod
    def _with_encoder_readout(encoder, projector="original"):
        if projector == "original" or (projector in (None, [], ())
                                       and not callable(getattr(encoder, "encode_features", None))):
            return encoder
        return _EncoderReadout(encoder, projector)

    @staticmethod
    def _select_projector(selections, projector):
        return selections.get("projector", "original") if projector == "original" else projector


_with_encoder_readout = _EncoderReadout._with_encoder_readout
_select_projector = _EncoderReadout._select_projector


def _window_input(encoder, x):
    """Use the encoder's declared sensor-window layout."""
    return x.transpose(1, 2).contiguous() if getattr(encoder, "input_layout", "time_major") == "channel_first" else x


def _check_gaussian_output(encoder, output, shape):
    """Check that both latent moments align with the encoder's declared geometry."""
    if (not isinstance(output, (tuple, list)) or len(output) != 2
            or any(getattr(moment, "shape", None) != shape for moment in output)):
        projector = getattr(encoder, "projector", None)
        producer = getattr(projector, "output_source", type(encoder).__name__)
        raise ValueError("{} must supply two {} tensors of shape {} for variational inference; received {}".format(
            producer, encoder.output_kind, shape, ProjectorPipeline._shape(output)))
    return output


def _with_gaussian_readout(encoder, projector, kind, latent_dim, *, spectral=False):
    """Keep the original distribution or build its parameterization on declared features."""
    if projector == "original":
        actual = encoder.output_kind
        if actual == kind:
            return encoder
        feature_kind, parameter = {
            "normal": ("vector", "scale"),
            "logvar_vector": ("vector", "logvar"),
            "logvar_sequence": ("sequence", "logvar"),
        }[kind]
        if actual == feature_kind:
            projection = GaussianProjection(encoder.output_size, latent_dim, parameter,
                                            input_kind=feature_kind, spectral=spectral)
            return _EncoderReadout(encoder, projection, raw=False)
    encoder = _with_encoder_readout(encoder, projector)
    require_output(encoder, kind)
    return encoder

from torch import nn
from rulforge.architectures.registry import build_auxiliary, build_decoder


class SRGANRUL(nn.Module):
    """Bundle the suspension-history discriminator and conditional generator.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    seq_len : int
        Number of time steps expected per sequence.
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
    hidden_sizes : sequence of int
        Widths of successive recurrent layers. Default is ``(30, 10)``.
    generator_hidden_sizes : sequence of int
        Widths of the conditional generator's dense layers. Default is ``(200,
        100)``.
    noise_dim : int
        Number of independent generator noise coordinates. Default is ``200``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    use_generator : bool
        Include the conditional generator. Default is ``True``.
    """
    def __init__(self, input_dim, seq_len, *, evidential=False, dropout=0.0,
                 channels_first=True, feature_extractor=None, hidden_sizes=(30, 10),
                 generator_hidden_sizes=(200, 100), noise_dim=200, selections=None, use_generator=True):
        super().__init__()
        selections = selections or {}
        self.discriminator = build_auxiliary(
            selections.get("discriminator", "discriminator"), contract="discriminator", input_dim=input_dim,
            feature_extractor=feature_extractor, channels_first=channels_first, evidential=evidential,
            encoder=selections.get("encoder"),
            projector=selections.get("projector", "original"),
            regressor=selections.get("evidential_regressor" if evidential else "regressor"),
            defaults=("discriminator", dict(hidden_sizes=hidden_sizes, dropout=dropout)))
        self.generator = None
        if use_generator:
            disc = self.discriminator
            feature_seq_len = (feature_extractor.output_length(seq_len)
                               if feature_extractor is not None else seq_len)
            self.generated_shape = ((disc.feature_dim, feature_seq_len) if channels_first
                                    else (feature_seq_len, disc.feature_dim))
            self.generator = build_decoder(
                selections.get("decoder", "conditional_generator"), input_kind="conditional_noise",
                output_kind="conditioned_window",
                n_features=disc.feature_dim, seq_len=feature_seq_len, channels_first=channels_first,
                defaults=("conditional_generator", dict(noise_dim=noise_dim, hidden_sizes=generator_hidden_sizes)))
            if type(getattr(self.generator, "noise_dim", None)) is not int or self.generator.noise_dim < 1:
                raise ValueError("SRGAN decoder must declare a positive noise_dim for conditional generation")

    def forward(self, x):
        """Predict RUL with the suspension-history discriminator.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences in (batch, channels, time) layout when
            channels_first is true, otherwise (batch, time, channels).

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Point RUL column or the four NIG parameters, each shaped (batch, 1).
        """
        return self.discriminator(x)

    def predict_with_representation(self, x):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor sequences in (batch, channels, time) layout when
            channels_first is true, otherwise (batch, time, channels).

        Returns
        -------
        tuple
            Prediction and the corresponding readout representation, with the batch
            axis first.
        """
        return self.discriminator(x, return_features=True)

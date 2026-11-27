"""SRGAN(-S) regression with optional handcrafted input features.

Notes
-----
**gan**

The gan preset uses the adversarial training plan. Uses the repository SRGAN-S
discriminator and generator with optional evidential, generated and neighbor
objectives. The generated contribution and evidential mode are disabled by
default. Start with ordered floating sensor windows (windows, time, channels),
grouped by trajectory. The suspension batch describes one censored trajectory
with observation times and reference neighbors. Fit labelled point MSE and the
configured suspension-history terms. The optional generator and evidential head
add separate objectives when enabled in compatible configurations.

The default components are model=gan, discriminator=discriminator,
decoder=conditional_generator, encoder=stacked_lstm, regressor=sigmoid_linear,
evidential_regressor=evidential. The configured loss slots are supervised=mse,
validation=rmse, evidential=evidential_nll, censored=gan_censored,
generator=mse. Prediction returns a deterministic point vector (observations,)
in dataset RUL units. The named preset and dataset determine architecture
geometry, training options and which component substitutions are accepted.
Inspect the resolved settings with :func:`rulforge.load_config`.

References
----------
A semi-supervised GAN method for RUL prediction using failure and suspension
histories. https://doi.org/10.1016/j.ymssp.2021.108657

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("gan", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from torch import nn

from rulforge.architectures.registry import build_auxiliary, build_decoder
from rulforge.configs import gan_preset


class SRGANRUL(nn.Module):
    """Bundle the suspension-history discriminator and conditional generator.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    seq_len : int
        Number of time steps expected per sequence.
    architecture : str
        Case-insensitive SRGAN architecture preset. Default is ``'SRGAN-S'``.
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``. Default is
        ``'cmapss'``.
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
    hidden_sizes : sequence of int or None
        Widths of successive hidden layers. Default is ``None``.
    generator_hidden_sizes : sequence of int
        Widths of the conditional generator's dense layers. Default is ``(200,
        100)``.
    noise_dim : int
        Number of independent generator noise coordinates. Default is ``200``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    use_generator : bool or None
        Include the conditional generator, or resolve its presence from the
        architecture preset. Default is ``None``.
    """
    def __init__(self, input_dim, seq_len, architecture='SRGAN-S',
                 dataset='cmapss', evidential=False, dropout=0.0,
                 channels_first=True, feature_extractor=None, hidden_sizes=None,
                 generator_hidden_sizes=(200, 100), noise_dim=200, selections=None, use_generator=None):
        """See the class documentation for initialization parameters."""
        super(SRGANRUL, self).__init__()
        selections = selections or {}
        architecture = architecture.upper()
        hidden_sizes, preset_generator = gan_preset(architecture, dataset, hidden_sizes)
        if use_generator is None:
            use_generator = preset_generator
        self.discriminator = build_auxiliary(
            selections.get("discriminator", "discriminator"), contract="discriminator", input_dim=input_dim,
            feature_extractor=feature_extractor, channels_first=channels_first, evidential=evidential,
            encoder=selections.get("encoder"),
            regressor=selections.get("evidential_regressor" if evidential else "regressor"),
            defaults=("discriminator", dict(hidden_sizes=hidden_sizes, dropout=dropout)))
        self.generator = None
        if use_generator:
            disc = self.discriminator
            feature_seq_len = (feature_extractor.output_length(seq_len)
                               if feature_extractor is not None else seq_len)
            self.generator = build_decoder(
                selections.get("decoder", "conditional_generator"), input_kind="conditional_noise",
                n_features=disc.feature_dim, seq_len=feature_seq_len, channels_first=channels_first,
                defaults=("conditional_generator", dict(noise_dim=noise_dim, hidden_sizes=generator_hidden_sizes)))
        self.architecture = architecture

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

"""Stochastic Koopman observables and sampled RUL regression.

Notes
-----
**koopman_vae**

The koopman_vae preset uses ordered pairs of sensor windows from the same
trajectory. Joint fitting combines empirical CRPS on observed RULs, Gaussian
KL for both windows, and alignment of the later Gaussian mean with its
observable projection. Forward-pair evaluation also computes Koopman
forecasts. Prediction scores the projected latent draws with a point readout.

The default components are encoder=probabilistic_lstm, regressor=tanh_mlp,
projection=koopman_projection, operator=koopman_operator. The configured loss
slots are supervised=empirical_crps, validation=sampled_rmse,
consistency=koopman_consistency, kl=standard_kl_scale. Prediction returns
empirical RUL draws (draws, observations) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.method_catalog`.

Base preset options

* ``koopman_weight`` (float, default 0.05)
  Weight of the later-window mean alignment objective.
* ``kl_weight`` (float, default 0.001)
  Weight of the Gaussian latent KL.
"""

from torch import nn

from rulforge.configs.model_configuration import _recurrent_gaussian_options
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components._registry import build_encoder, build_regressor
from rulforge.components.generic.encoder_readout import _with_gaussian_readout
from rulforge.methods.representation_learning._sampled_prediction import latent_sample_forecast
from rulforge.methods._fitting import _FittableModel
from rulforge.components.representation_learning.metric_learning.koopman.koopman_vae_network import _KoopmanVAENetwork
from .._dynamics_plan import dynamics_plan


class KoopmanVAE(_FittableModel):
    """Recurrent Gaussian encoder with Koopman consistency and sampled RUL regression."""

    _stages = staticmethod(dynamics_plan)

    _preset = "koopman_vae"

    def _forecast(self, model, loader, scale, device):
        draws = getattr(model, "rul_config", self._config)["inference"]["draws"]
        return latent_sample_forecast(model, loader, scale, device, draws)

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, kl_weight=None,
                 koopman_weight=None, checkpoint_warmup=None, training_draws=None, num_layers_1_lstm=None,
                 num_hidden_1_lstm=None, num_hidden2_lstm=None, attention_size=None, dropout=None,
                 hidden_dims=None, regressor_dropout=None, koopman_dim=None, exponential_smoothing=None,
                 smoothing_span=None, draws=None, scheduler_factor=None, scheduler_patience=None,
                 scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder="original", projector="original",
                 regressor="original", observable_projector="original"):
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                kl_weight=kl_weight,
                koopman_weight=koopman_weight,
                checkpoint_warmup=checkpoint_warmup,
                training_draws=training_draws,
                architecture=dict(
                    encoder=dict(
                        num_layers_1_lstm=num_layers_1_lstm,
                        num_hidden_1_lstm=num_hidden_1_lstm,
                        num_hidden2_lstm=num_hidden2_lstm,
                        attention_size=attention_size,
                        dropout=dropout,
                    ),
                    regressor=dict(hidden_dims=hidden_dims, dropout=regressor_dropout),
                    koopman_dim=koopman_dim,
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
                inference=dict(draws=draws),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )
        if observable_projector != "original":
            self._components["observable_projector"] = observable_projector

    _network = _KoopmanVAENetwork

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        sample = next(iter(data.train))[0]
        seq_len, channels = sample.shape[1:]
        arch, selections = config["architecture"], config["architectures"]
        supplied = isinstance(selections["encoder"], nn.Module)
        extractor = feature_extractor if supplied else None
        length, width = extractor.output_shape(seq_len, channels) if extractor is not None else (seq_len, channels)
        encoder = build_encoder(selections["encoder"], window_shape=(length, width),
                                feature_extractor=None if supplied else feature_extractor,
                                defaults=("probabilistic_lstm", _recurrent_gaussian_options(arch["encoder"]))).to(device)
        encoder = _with_gaussian_readout(encoder, selections.get("projector", "original"),
                                         "normal", arch["encoder"]["num_hidden2_lstm"]).to(device)
        observable = selections.get("observable_projector", "original")
        width = arch["koopman_dim"]
        if observable != "original":
            observable = ProjectorPipeline(observable, input_kind="vector", input_size=encoder.output_size,
                                           source="sampled Gaussian latent")
            if observable.output_kind != "vector" or observable.output_size is None:
                raise ValueError("KoopmanVAE observable projector must produce vectors of a known width")
            width = observable.output_size
        if width != encoder.output_size:
            raise ValueError("KoopmanVAE consistency compares Gaussian means of width {} with "
                             "projected means of width {}; the widths must match".format(encoder.output_size, width))
        readout = build_regressor(selections["regressor"], input_dim=width, input_kind="vector",
                                  prediction_kind="point_column", defaults=("tanh_mlp", arch["regressor"]))
        return _KoopmanVAENetwork(encoder=encoder, regressor=readout, latent_dim=encoder.output_size,
                                 koopman_dim=width, selections=selections, feature_extractor=extractor,
                                 observable_projector=observable), {}


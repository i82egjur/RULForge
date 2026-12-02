"""Joint recurrent variational reconstruction and sampled RUL prediction."""

from torch import nn

from rulforge.components._registry import build_decoder, build_encoder, build_regressor
from rulforge.components.generic.encoder_readout import _with_gaussian_readout
from rulforge.methods.representation_learning._sampled_prediction import latent_sample_forecast
from rulforge.methods._fitting import _FittableModel
from rulforge.components.representation_learning.generative.recurrent.recurrent_network import (
    RecurrentVAE,
)
from rulforge.configs.model_configuration import _recurrent_gaussian_options
from ._recurrent_plan import recurrent_plan


class RVAE(_FittableModel):
    """Joint recurrent variational reconstruction and sampled RUL regression."""

    _stages = staticmethod(recurrent_plan)

    _preset = "rvae"

    def _forecast(self, model, loader, scale, device):
        draws = getattr(model, "rul_config", self._config)["inference"]["draws"]
        return latent_sample_forecast(model, loader, scale, device, draws)

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, kl_weight=None,
                 reconstruction_weight=None, checkpoint_warmup=None, kl_epsilon=None, training_draws=None,
                 num_layers_1_lstm=None, num_hidden_1_lstm=None, num_hidden2_lstm=None,
                 attention_size=None, encoder_dropout=None, num_layers_lstm=None, num_hidden_lstm=None,
                 decoder_dropout=None, hidden_dims=None, exponential_smoothing=None,
                 smoothing_span=None, draws=None, scheduler_factor=None, scheduler_patience=None,
                 scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder="original", projector="original",
                 regressor="original", decoder="original"):
        if decoder is None:
            raise ValueError("RVAE requires a sensor decoder for joint reconstruction")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                kl_weight=kl_weight,
                reconstruction_weight=reconstruction_weight,
                checkpoint_warmup=checkpoint_warmup,
                kl_epsilon=kl_epsilon,
                training_draws=training_draws,
                architecture=dict(
                    encoder=dict(
                        num_layers_1_lstm=num_layers_1_lstm,
                        num_hidden_1_lstm=num_hidden_1_lstm,
                        num_hidden2_lstm=num_hidden2_lstm,
                        attention_size=attention_size,
                        dropout=encoder_dropout,
                    ),
                    decoder=dict(
                        num_layers_lstm=num_layers_lstm,
                        num_hidden_lstm=num_hidden_lstm,
                        dropout=decoder_dropout,
                    ),
                    regressor=dict(hidden_dims=hidden_dims),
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

    _network = RecurrentVAE

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        sample = next(iter(data.train))[0]
        seq_len, channels = sample.shape[1:]
        arch, selections = config["architecture"], config["architectures"]
        supplied = isinstance(selections["encoder"], nn.Module)
        extractor = feature_extractor if supplied else None
        target_length, target_channels = (feature_extractor.output_shape(seq_len, channels)
                                          if feature_extractor is not None else (seq_len, channels))
        encoder = build_encoder(selections["encoder"],
                                window_shape=(target_length, target_channels) if supplied else (seq_len, channels),
                                feature_extractor=None if supplied else feature_extractor,
                                defaults=("probabilistic_lstm", _recurrent_gaussian_options(arch["encoder"])))
        encoder = _with_gaussian_readout(encoder, selections.get("projector", "original"),
                                         "normal", arch["encoder"]["num_hidden2_lstm"])
        decoder = build_decoder(selections["decoder"], input_kind="vector", latent_dim=encoder.output_size,
                                seq_len=target_length, output_dim=target_channels, output_kind="sensor_window",
                                defaults=("recurrent", arch["decoder"]))
        readout = build_regressor(selections["regressor"], input_kind="vector", prediction_kind="point_column",
                                  input_dim=encoder.output_size, defaults=("affine", arch["regressor"]))
        return RecurrentVAE(encoder, decoder, regressor=readout, feature_extractor=extractor), {}

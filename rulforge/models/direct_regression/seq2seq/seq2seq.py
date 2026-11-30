"""Sequence-to-sequence RUL prediction with feature and temporal attention.

Notes
-----
**attention**

The attention preset uses the supervised training plan. Feature attention
precedes a recurrent encoder and attentive readout. Exact source schedule and
attribution are unresolved. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Fit feature attention,
recurrent encoding and the attention decoder jointly by MSE. Use RMSE for
validation.

The default components are model=seq2seq, encoder=seq2seq_lstm,
decoder=seq2seq_lstm, regressor=linear. The configured loss slots are
supervised=mse, validation=rmse. Prediction returns a deterministic point
vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.model_catalog`.
"""

from ..._fitting import _FittableModel


from rulforge.models.direct_regression.seq2seq.components.sequence_network import EncoderDecoder

from rulforge.architectures.registry import build_decoder
from rulforge.architectures.registry import build_encoder
from rulforge.architectures.registry import require_output


class AttentionLSTM(_FittableModel):
    """Recurrent encoder-decoder with feature and additive attention."""

    _preset = "attention"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, weight_decay=None, num_layers=None,
                 hidden_dim=None, attention_multiplier=None, feature_attention_size=None,
                 exponential_smoothing=None, smoothing_span=None, scheduler_factor=None,
                 scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, lr=None,
                 seed=0, device=None, window_size=None, feature_extractor=None, encoder=None,
                 projector="original", regressor=None, decoder=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                weight_decay=weight_decay,
                architecture=dict(
                    num_layers=num_layers,
                    hidden_dim=hidden_dim,
                    attention_multiplier=attention_multiplier,
                    feature_attention_size=feature_attention_size,
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )

    _network = EncoderDecoder

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        sample, _ = next(iter(data.train))
        length, channels = sample.shape[1:]
        input_size = channels
        if feature_extractor is not None:
            length, input_size = feature_extractor.output_shape(length, channels)
        selections, arch = config["architectures"], config["architecture"]
        encoder = build_encoder(selections["encoder"], input_dim=input_size,
                                defaults=("lstm_state", dict(num_layers=arch["num_layers"], hidden_dim=arch["hidden_dim"])))
        require_output(encoder, "lstm_state")
        decoder = build_decoder(
            selections["decoder"], input_kind="lstm_state", input_size=input_size,
            num_layers=encoder.num_layers, num_hidden=encoder.output_size, seq_len=length,
            regressor=selections["regressor"],
            defaults=("seq2seq_lstm", dict(attention_size=channels * arch["attention_multiplier"])))
        model = EncoderDecoder(encoder=encoder,
            decoder=decoder,
            input_size=channels,
            feature_extractor=feature_extractor,
            projector=selections.get("projector", "original"),
            **dict(feature_attention_size=arch["feature_attention_size"]))
        return model, {}

from .components.sequence_network import EncoderDecoder

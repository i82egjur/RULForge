"""Joint recurrent variational reconstruction and sampled RUL prediction."""

from torch import nn

from rulforge.configs.model_configuration import resolve_option
from rulforge.components._registry import build_decoder, build_encoder, build_regressor
from rulforge.components.generic.encoder_readout import _with_gaussian_readout
from rulforge.methods.representation_learning._sampled_prediction import latent_sample_forecast
from rulforge.methods._fitting import _FittableModel
from rulforge.components.representation_learning.generative.recurrent.recurrent_network import (
    RecurrentVAE,
)
from ._recurrent_plan import recurrent_plan


class RVAE(_FittableModel):
    """Joint recurrent variational reconstruction and sampled RUL regression.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    weight_decay : float or None
        Optimizer weight decay coefficient.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    kl_weight : float or None
        Weight on the latent Gaussian Kullback–Leibler penalty.
    reconstruction_weight : float or None
        Weight on the sensor reconstruction objective.
    checkpoint_warmup : int or None
        Number of initial epochs before validation checkpoints are eligible
        for selection.
    kl_epsilon : float or None
        Small positive term used in the latent Gaussian KL calculation.
    training_draws : int or None
        Number of stochastic draws used to estimate the training objective.
    encoder_lstm_layers : int or None
        Number of recurrent layers in the default encoder.
    num_layers_1_lstm : int or None
        Compatibility alias for ``encoder_lstm_layers``.
    encoder_first_lstm_hidden_dim : int or None
        Hidden width of each recurrent layer in the default encoder.
    num_hidden_1_lstm : int or None
        Compatibility alias for ``encoder_first_lstm_hidden_dim``.
    encoder_second_lstm_hidden_dim : int or None
        Width of the encoder output before the RUL readout.
    num_hidden2_lstm : int or None
        Compatibility alias for ``encoder_second_lstm_hidden_dim``.
    attention_size : int or None
        Internal width for attention scoring in the default encoder.
    encoder_dropout : float or None
        Dropout probability in the default encoder.
    decoder_lstm_layers : int or None
        Number of recurrent layers in the default decoder.
    num_layers_lstm : int or None
        Compatibility alias for ``decoder_lstm_layers``.
    decoder_lstm_hidden_dim : int or None
        Hidden width of each recurrent layer in the default decoder.
    num_hidden_lstm : int or None
        Compatibility alias for ``decoder_lstm_hidden_dim``.
    decoder_dropout : float or None
        Dropout probability in the default decoder.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers in the default regression head.
    exponential_smoothing : bool or None
        Apply exponential smoothing separately within each input window.
    smoothing_span : int or None
        Span of exponential smoothing in time steps within each sensor
        window.
    draws : int or None
        Number of stochastic forward draws used for each prediction.
    scheduler_factor : float or None
        Multiplicative reduction applied to the learning rate on a
        validation plateau.
    scheduler_patience : int or None
        Number of epochs of stalled validation progress before reducing the
        learning rate.
    scheduler_min_lr : float or None
        Lower bound on the scheduled learning rate.
    epochs : int or None
        Maximum number of supervised training epochs.
    batch_size : int or None
        Maximum number of observations in a training mini-batch.
    learning_rate : float or None
        Learning rate for the primary training stage.
    lr : float or None, optional
        Historical spelling of learning_rate for existing callers.
    seed : int
        Random seed for initialization and fitting.
    device : str or torch.device or None
        PyTorch device used for training and prediction. None uses the
        library's device selection.
    window_size : int or None
        Number of time steps in each window created from raw trajectories.
    feature_extractor : FeatureExtractor or None
        Sensor feature transformation applied to each window before learned
        encoding.
    encoder : str or torch.nn.Module
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module
        Built-in selection or initialized prediction head that consumes the
        method's representation.
    decoder : str or torch.nn.Module
        Built-in selection or initialized decoder satisfying the method's
        reconstruction or generation contract.
    """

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
                 regressor="original", decoder="original",
                 encoder_lstm_layers=None, encoder_first_lstm_hidden_dim=None,
                 encoder_second_lstm_hidden_dim=None, decoder_lstm_layers=None,
                 decoder_lstm_hidden_dim=None):
        encoder_lstm_layers = resolve_option(encoder_lstm_layers, num_layers_1_lstm, "encoder_lstm_layers", "num_layers_1_lstm")
        encoder_first_lstm_hidden_dim = resolve_option(encoder_first_lstm_hidden_dim, num_hidden_1_lstm, "encoder_first_lstm_hidden_dim", "num_hidden_1_lstm")
        encoder_second_lstm_hidden_dim = resolve_option(encoder_second_lstm_hidden_dim, num_hidden2_lstm, "encoder_second_lstm_hidden_dim", "num_hidden2_lstm")
        decoder_lstm_layers = resolve_option(decoder_lstm_layers, num_layers_lstm, "decoder_lstm_layers", "num_layers_lstm")
        decoder_lstm_hidden_dim = resolve_option(decoder_lstm_hidden_dim, num_hidden_lstm, "decoder_lstm_hidden_dim", "num_hidden_lstm")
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
                        num_layers_1_lstm=encoder_lstm_layers,
                        num_hidden_1_lstm=encoder_first_lstm_hidden_dim,
                        num_hidden2_lstm=encoder_second_lstm_hidden_dim,
                        attention_size=attention_size,
                        dropout=encoder_dropout,
                    ),
                    decoder=dict(
                        num_layers_lstm=decoder_lstm_layers,
                        num_hidden_lstm=decoder_lstm_hidden_dim,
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
                                input_dim=target_channels if supplied else channels,
                                seq_len=target_length if supplied else seq_len,
                                feature_extractor=None if supplied else feature_extractor,
                                defaults=("probabilistic_lstm", arch["encoder"]))
        encoder = _with_gaussian_readout(encoder, selections.get("projector", "original"),
                                         "normal", arch["encoder"]["num_hidden2_lstm"])
        decoder = build_decoder(selections["decoder"], input_kind="vector", latent_dim=encoder.output_size,
                                seq_len=target_length, output_dim=target_channels, output_kind="sensor_window",
                                defaults=("recurrent", arch["decoder"]))
        readout = build_regressor(selections["regressor"], input_kind="vector", prediction_kind="point_column",
                                  input_dim=encoder.output_size, defaults=("affine", arch["regressor"]))
        return RecurrentVAE(encoder, decoder, regressor=readout, feature_extractor=extractor), {}

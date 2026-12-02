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

from rulforge.configs.model_configuration import resolve_option
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components._registry import build_encoder, build_regressor
from rulforge.components.generic.encoder_readout import _with_gaussian_readout
from rulforge.methods.representation_learning._sampled_prediction import latent_sample_forecast
from rulforge.methods._fitting import _FittableModel
from rulforge.components.representation_learning.metric_learning.koopman.koopman_vae_network import _KoopmanVAENetwork
from .._dynamics_plan import dynamics_plan


class KoopmanVAE(_FittableModel):
    """Recurrent Gaussian encoder with Koopman consistency and sampled RUL regression.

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
    koopman_weight : float or None
        Weight on the error between encoded and evolved latent states.
    checkpoint_warmup : int or None
        Number of initial epochs before validation checkpoints are eligible
        for selection.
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
    dropout : float or None
        Dropout probability in the default network.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers in the default regression head.
    regressor_dropout : float or None
        Dropout probability in the default RUL prediction head.
    koopman_dim : int or None
        Dimension of the observables propagated by the Koopman operator.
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
    observable_projector : str or torch.nn.Module
        Built-in selection or initialized projector mapping latent states to
        Koopman observables.
    """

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
                 regressor="original", observable_projector="original",
                 encoder_lstm_layers=None, encoder_first_lstm_hidden_dim=None,
                 encoder_second_lstm_hidden_dim=None):
        encoder_lstm_layers = resolve_option(encoder_lstm_layers, num_layers_1_lstm, "encoder_lstm_layers", "num_layers_1_lstm")
        encoder_first_lstm_hidden_dim = resolve_option(encoder_first_lstm_hidden_dim, num_hidden_1_lstm, "encoder_first_lstm_hidden_dim", "num_hidden_1_lstm")
        encoder_second_lstm_hidden_dim = resolve_option(encoder_second_lstm_hidden_dim, num_hidden2_lstm, "encoder_second_lstm_hidden_dim", "num_hidden2_lstm")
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
                        num_layers_1_lstm=encoder_lstm_layers,
                        num_hidden_1_lstm=encoder_first_lstm_hidden_dim,
                        num_hidden2_lstm=encoder_second_lstm_hidden_dim,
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
        encoder = build_encoder(selections["encoder"], input_dim=width, seq_len=length,
                                feature_extractor=None if supplied else feature_extractor,
                                defaults=("probabilistic_lstm", arch["encoder"])).to(device)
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


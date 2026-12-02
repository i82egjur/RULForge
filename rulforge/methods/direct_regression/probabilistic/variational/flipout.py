"""Convolutional and recurrent Flipout regression."""

from rulforge.methods._options import deprecated_selector
from torch import nn

from rulforge.core.inference.batches import collect_predictions
from rulforge.components.direct_regression.variational.prediction import gaussian_mixture

from rulforge.components.direct_regression.variational.recurrent_network import BayesianRUL
from rulforge.methods.direct_regression.probabilistic._gaussian import _GaussianRegression
from rulforge.methods.direct_regression.supervised import regression_stage
from rulforge.methods.direct_regression.validation import point_validation_score


class FlipoutRegression(_GaussianRegression):
    """Fit a Flipout weight posterior and predict Gaussian mixtures.

    The default uses the convolutional weight posterior and its conditional
    Gaussian objective. Select encoder="lstm" for recurrent Flipout gates,
    a Flipout MLP, a weighted KL penalty and the original recurrent scheduler.
    A recurrent module must provide a sampled sequence and weight KL.

    Parameters
    ----------
    encoder : str or torch.nn.Module or None
        Built-in encoder selection or initialized network providing features
        to the prediction readout.
    backbone : str or torch.nn.Module or None
        Deprecated alias for encoder.
    projector : str, torch.nn.Module, or sequence or None
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module or None
        Built-in selection or initialized prediction head that consumes the
        method's representation.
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
    draws : int or None
        Number of stochastic forward draws used for each prediction.
    predictive_samples : int or None
        Number of Gaussian predictive mixture samples to return per
        observation. Zero omits the sample array.
    pretrain_epochs : int or None
        Maximum number of epochs in the representation or initialization
        stage.
    training_draws : int or None
        Number of stochastic draws used to estimate the training objective.
    configuration : mapping or str or None
        Configuration overrides or a supported saved configuration used to
        assemble the method.
    """

    _preset = "bayesrul_fo"

    def __init__(self, *, encoder=None, projector=None, regressor=None,
                 epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, draws=None, predictive_samples=None,
                 pretrain_epochs=None, training_draws=None, configuration=None, backbone=None):
        encoder = deprecated_selector(encoder, backbone, "encoder", "backbone")
        recurrent = encoder in ("lstm", "bayesian_lstm") if isinstance(encoder, str) else (
            getattr(encoder, "output_kind", None) == "sampled_sequence")
        if recurrent:
            self._preset = "bayesian_lstm"
            if isinstance(encoder, str):
                encoder = "bayesian_lstm"
            if any(option is not None for option in (pretrain_epochs, training_draws, predictive_samples)):
                raise ValueError("The recurrent Flipout recipe trains directly with weight KL and returns mixture components")
        super().__init__(encoder=encoder, projector=projector, regressor=regressor,
                         epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed, device=device,
                         window_size=window_size, feature_extractor=feature_extractor, draws=draws,
                         predictive_samples=predictive_samples, pretrain_epochs=pretrain_epochs,
                         training_draws=training_draws, configuration=configuration)

    def _stages(self, trainer):
        if self._preset != "bayesian_lstm":
            return super()._stages(trainer)

        def objective(model, batch):
            x, y = batch
            mean, sigma = model(x, sample=True)
            return trainer.regression_loss(mean, sigma, y, model.kl_loss())

        def validate(model):
            def prediction(x):
                means, _ = model(x, sample=True, n_samples=trainer.hyperparameters["validation_draws"])
                return means.mean(dim=0)

            data = trainer.loaders
            return point_validation_score(model, data.validation, 1. if data.scale is None else data.scale,
                                          trainer.device, prediction, trainer.validation_loss)

        return (), (regression_stage(trainer, objective, validate),)

    def _forecast(self, model, loader, scale, device):
        if self._preset != "bayesian_lstm":
            return super()._forecast(model, loader, scale, device)
        draws = getattr(model, "rul_config", self._config)["inference"]["draws"]

        def batch(candidate, x, y):
            if hasattr(candidate, "predict_components"):
                loc, std, latent = candidate.predict_components(x, draws)
                latents = (latent.mean(dim=0),)
            else:
                loc, std = candidate(x, sample=True, n_samples=draws)
                latents = ()
            return y, latents, (loc.reshape(draws, -1), std.reshape(draws, -1))

        def summarize(columns, scale):
            return dict(distribution=gaussian_mixture(columns, scale))

        return collect_predictions(model, loader, scale, device, batch, summarize)

    def _initialize_network(self, config, loaders, device, extractor):
        if config["training"]["builder"] != "bayesian_rul":
            return super()._initialize_network(config, loaders, device, extractor)
        selections = config["architectures"]
        encoder = selections["encoder"]
        if isinstance(encoder, nn.Module) and not callable(getattr(encoder, "kl_loss", None)):
            raise ValueError("The recurrent Flipout backbone requires sampled recurrent gates and kl_loss()")
        length, channels = next(iter(loaders.train))[0].shape[1:]
        return BayesianRUL(seq_len=length, input_dim=channels, selections=selections,
                           feature_extractor=extractor, **config["architecture"]), {}

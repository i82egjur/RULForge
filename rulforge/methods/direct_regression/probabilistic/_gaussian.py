"""Shared conditional Gaussian regression and posterior training."""

from rulforge.methods._options import deprecated_selector
from rulforge.components.direct_regression.variational.gaussian_rul import GaussianRUL
from rulforge.methods._fitting import _FittableModel
from rulforge.components.generic.training.standard import optimization
from rulforge.components.direct_regression.variational.prediction import conditional_gaussian_forecast
from ._gaussian_plan import gaussian_plan


class _GaussianRegression(_FittableModel):
    """Fit conditional Gaussian models using the recipe selected by the class."""

    _stages = staticmethod(gaussian_plan)
    _forecast = staticmethod(conditional_gaussian_forecast)

    _network = GaussianRUL

    def __init__(self, *, encoder=None, projector=None, regressor=None,
                 epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, draws=None, predictive_samples=None,
                 pretrain_epochs=None, training_draws=None, configuration=None, backbone=None):
        encoder = deprecated_selector(encoder, backbone, "encoder", "backbone")
        options = dict(configuration or {})
        if draws is not None or predictive_samples is not None:
            options["inference"] = dict(options.get("inference", {}), **self._supplied(
                dict(draws=draws, predictive_samples=predictive_samples)))
        if pretrain_epochs is not None or training_draws is not None:
            settings = dict(options.get("bayesrul", {}))
            settings["posterior"] = dict(settings.get("posterior", {}), **self._supplied(
                dict(pretrain_epochs=pretrain_epochs, training_draws=training_draws)))
            options["bayesrul"] = settings
        super().__init__(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed, device=device,
                         window_size=window_size, feature_extractor=feature_extractor, encoder=encoder,
                         projector="original" if projector is None else projector, regressor=regressor,
                         overrides=options)

    def _initialize_network(self, config, data, device, feature_extractor):
        shape = self._input_shape(data, feature_extractor)
        selections = config["architectures"]
        model = self._conditional_model(config, shape, selections["encoder"], selections["regressor"],
                                        feature_extractor)
        return model, self._optimization_options(config)

    @staticmethod
    def _input_shape(data, feature_extractor):
        shape = tuple(next(iter(data.train))[0].shape[1:])
        return shape if feature_extractor is None else feature_extractor.output_shape(*shape)

    @staticmethod
    def _conditional_model(config, shape, encoder, regressor, feature_extractor, *, method=None):
        settings = config["bayesrul"]
        return GaussianRUL(input_shape=shape, encoder=encoder, regressor=regressor,
                           feature_extractor=feature_extractor,
                           method=settings["method"] if method is None else method,
                           posterior=settings["posterior"],
                           projector=config["architectures"].get("projector", "original"),
                           **config["architecture"])

    @staticmethod
    def _optimization_options(config):
        return dict(optimization_strategy=optimization(
            config, weight_decay=config["weight_decay"], options=config["optimizer"],
            clip=config["max_grad_norm"], clip_kind=config["bayesrul"]["clip_kind"]))

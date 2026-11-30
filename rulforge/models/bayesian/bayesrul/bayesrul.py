"""Conditional Gaussian BayesRUL and its uncertainty variants."""
from rulforge.models._fitting import _FittableModel


from rulforge.models.bayesian.bayesrul.components.gaussian_rul import GaussianRUL

import torch


class BayesRUL(_FittableModel):
    """Predict conditional Gaussian RUL, optionally integrating weight uncertainty."""

    _preset = "bayesrul"

    def __init__(self, *, variant="heteroscedastic", evaluation_batch_size=None, early_stopping=None,
                 weight_decay=None, max_grad_norm=None, activation=None, dropout=None, bias=None,
                 exponential_smoothing=None, smoothing_span=None, normalize_rul=None, step=None,
                 draws=None, variance_convention=None, predictive_samples=None, optimizer_betas=None,
                 optimizer_eps=None, prior_loc=None, prior_scale=None, initial_scale=None,
                 initialize_from_weights=None, pretrain_lr=None, pretrain_weight_decay=None,
                 training_draws=None, normalization=None, radial_kl=None, ensemble_size=None,
                 pretrain_epochs=None, epochs=None, batch_size=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder=None, projector="original",
                 regressor=None):
        from rulforge.configs._model_names import resolve_method

        self._preset = resolve_method("bayesrul", variant)
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                weight_decay=weight_decay,
                max_grad_norm=max_grad_norm,
                architecture=dict(
                    activation=activation,
                    dropout=dropout,
                    bias=bias,
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                    normalize_rul=normalize_rul,
                    step=step,
                ),
                inference=dict(
                    draws=draws,
                    variance_convention=variance_convention,
                    predictive_samples=predictive_samples,
                ),
                optimizer=dict(betas=optimizer_betas, eps=optimizer_eps),
                bayesrul=dict(
                    posterior=dict(
                        prior_loc=prior_loc,
                        prior_scale=prior_scale,
                        initial_scale=initial_scale,
                        initialize_from_weights=initialize_from_weights,
                        pretrain_lr=pretrain_lr,
                        pretrain_weight_decay=pretrain_weight_decay,
                        training_draws=training_draws,
                        normalization=normalization,
                        radial_kl=radial_kl,
                        pretrain_epochs=pretrain_epochs,
                    ),
                ),
                ensemble=dict(size=ensemble_size),
            ),
        )

    _network = GaussianRUL

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        from copy import deepcopy

        from rulforge.inference.ensemble import DeepEnsemble
        from rulforge.training.base import BaseTrainer
        from rulforge.training.strategies.optimization.standard import optimization

        settings = config["bayesrul"]
        method = settings["method"]
        shape = tuple(next(iter(data.train))[0].shape[1:])
        if feature_extractor is not None:
            shape = feature_extractor.output_shape(*shape)
        selections = config["architectures"]
        options = dict(optimization_strategy=optimization(
            config, weight_decay=config["weight_decay"], options=config["optimizer"],
            clip=config["max_grad_norm"], clip_kind=settings["clip_kind"]))

        def member(copy_components=False):
            encoder, regressor, extractor = selections["encoder"], selections["regressor"], feature_extractor
            projector = selections.get("projector", "original")
            if copy_components:
                encoder, regressor, extractor = deepcopy((encoder, regressor, extractor))
            return GaussianRUL(input_shape=shape,
                encoder=encoder,
                regressor=regressor,
                feature_extractor=extractor,
                method="hnn" if method == "de" else method,
                posterior=settings["posterior"],
                projector=projector,
                **config["architecture"])

        if method != "de":
            return member(), options
        from rulforge.architectures.projector.pipeline import projector_stages

        if any(isinstance(stage, torch.nn.Module) for stage in projector_stages(selections.get("projector"))):
            raise ValueError("Ensemble projectors must use registry selections to build independent members")
        if any(isinstance(component, torch.nn.Module) and any(p.requires_grad for p in component.parameters())
               for component in (selections["encoder"], selections["regressor"], feature_extractor)):
            raise ValueError("Ensemble trainable components must be independently built from registry selections")
        seed = config["ensemble"]["seed"]
        seeds = [(seed + index) % (2 ** 32) for index in range(config["ensemble"]["size"])]
        members = []
        for value in seeds:
            BaseTrainer.seed(value)
            members.append(member(copy_components=True))
        return DeepEnsemble(members, seeds), dict(options, model_device="cpu")


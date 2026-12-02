"""Independent Gaussian regressors with predictive mixture aggregation."""

from rulforge.methods._options import deprecated_selector
from copy import deepcopy

from torch import nn

from rulforge.components.direct_regression.ensemble.ensemble import DeepEnsemble
from rulforge.components.generic.projectors.pipeline import projector_stages
from rulforge.core.training.seed import seed_training
from rulforge.core.training.stage import Stage
from rulforge.core.training.validation import batch_mean

from ._gaussian import _GaussianRegression
from ._gaussian_plan import gaussian_nll_objective


class DeepEnsembleRegression(_GaussianRegression):
    """Fit separately seeded Gaussian predictors.

    Register components by name or provide a zero-argument member_factory
    that returns a fresh PyTorch model producing location and scale columns.
    The recipe sets the member seed before invoking the factory.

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
    member_factory : callable or None
        Factory for initializing each separately trained ensemble member.
    ensemble_size : int or None
        Number of independently initialized ensemble members.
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
    predictive_samples : int or None
        Number of Gaussian predictive mixture samples to return per
        observation. Zero omits the sample array.
    configuration : mapping or str or None
        Configuration overrides or a supported saved configuration used to
        assemble the method.
    """

    _preset = "bayesrul_de"

    def __init__(self, *, encoder=None, projector=None, regressor=None, member_factory=None,
                 ensemble_size=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, predictive_samples=None, configuration=None, backbone=None):
        encoder = deprecated_selector(encoder, backbone, "encoder", "backbone")
        if member_factory is not None:
            if not callable(member_factory):
                raise TypeError("member_factory must be callable")
            if any(part is not None for part in (encoder, projector, regressor, feature_extractor)):
                raise ValueError("Supply member_factory or the components to build each ensemble member")
        self._member_factory = member_factory
        options = dict(configuration or {})
        if ensemble_size is not None:
            options["ensemble"] = dict(options.get("ensemble", {}), size=ensemble_size)
        super().__init__(encoder=encoder, projector=projector, regressor=regressor,
                         epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed, device=device,
                         window_size=window_size, feature_extractor=feature_extractor,
                         predictive_samples=predictive_samples, configuration=options)

    def _initialize_network(self, config, data, device, feature_extractor):
        shape = self._input_shape(data, feature_extractor)
        selections = config["architectures"]
        components = (selections["encoder"], selections["regressor"], feature_extractor)
        if self._member_factory is None:
            if any(isinstance(stage, nn.Module) for stage in projector_stages(selections.get("projector"))):
                raise ValueError("Ensemble projectors must use registry selections to build independent members")
            if any(isinstance(component, nn.Module) and any(p.requires_grad for p in component.parameters())
                   for component in components):
                raise ValueError("Ensemble trainable components must be independently built from registry selections")

        ensemble = config["ensemble"]
        seeds = [(ensemble["seed"] + index) % (2 ** 32) for index in range(ensemble["size"])]
        members = []
        for seed in seeds:
            seed_training(seed)
            member = (self._member_factory() if self._member_factory is not None
                      else self._conditional_model(config, shape, *deepcopy(components), method="hnn"))
            members.append(member)
        return DeepEnsemble(members, seeds), dict(self._optimization_options(config), model_device="cpu")

    @staticmethod
    def _stages(trainer):
        config, data = trainer.hyperparameters, trainer.loaders
        objective = gaussian_nll_objective(trainer.regression_loss)
        validate = (batch_mean(data.validation, objective, trainer.device, weighted=True)
                    if data.validation is not None else None)

        def member_stage(index, member, seed):
            def seed_first_epoch(epoch):
                if epoch == 1:
                    seed_training(seed)

            return Stage("member_{:03d}".format(index), member, data.train, config["epochs"], objective,
                         trainer.optimization_strategy, trainer.fine_tuning_strategy,
                         validate, config["early_stopping"], start_epoch=seed_first_epoch, release_to_cpu=True)

        return (), tuple(member_stage(index, member, seed)
                         for index, (member, seed) in enumerate(zip(trainer.model.members, trainer.model.seeds)))

"""Autoencoder pretraining followed by supervised RUL regression."""

from torch import nn

from rulforge.components.direct_regression.architectures.convolutional.cnn import CNN
from rulforge.components._reconstruction import select_reconstruction
from rulforge.components.representation_learning.fine_tuning import Frozen, Joint
from rulforge.methods._options import deprecated_selector
from rulforge.methods._fitting import _FittableModel
from rulforge.methods._prediction import gaussian_forecast
from rulforge.methods._modular import component_predictor
from .._paired_cnn import _initialize_paired_cnn
from .._paired_plan import paired_reconstruction_plan
from ._plan import window_reconstruction_plan


class AE(_FittableModel):
    """Reconstruct sensor windows, then train a RUL readout on the encoder.

    The default uses independently batched reconstruction windows. The
    cnn_autoencoder preset uses paired windows, encoder transfer, and optional
    domain discrimination. Each loss accepts its registered name or a callable.

    Parameters
    ----------
    architecture : str or None
        Select ``cnn_autoencoder`` for paired-window pretraining and encoder
        transfer. None uses the independently composed window reconstruction.
    preset : str or None
        Deprecated alias for architecture.
    encoder : str or torch.nn.Module or None
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence or None
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    decoder : str or torch.nn.Module or None
        Built-in selection or initialized decoder satisfying the method's
        reconstruction or generation contract.
    regressor : str or torch.nn.Module or None
        Built-in selection or initialized prediction head that consumes the
        method's representation.
    reconstruction_loss : callable or None
        Objective comparing a decoded window with its sensor target.
    regression_loss : callable or None
        Objective comparing predictions with observed RUL.
    fine_tuning : callable or None
        Selects the neural parameters to optimize during supervised fine-
        tuning.
    pretrain_epochs : int or None
        Maximum number of epochs in the representation or initialization
        stage.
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
    configuration : mapping or str or None
        Configuration overrides or a supported saved configuration used to
        assemble the method.
    """

    _network = CNN
    _preset = "cnn_autoencoder"

    def __init__(self, *, architecture=None, preset=None, encoder=None, projector=None, decoder=None, regressor=None,
                 reconstruction_loss=None, regression_loss=None, fine_tuning=None,
                 pretrain_epochs=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, configuration=None):
        architecture = deprecated_selector(architecture, preset, "architecture", "preset", allow_same=True)
        if architecture is not None:
            select_reconstruction(architecture, "AE", "a transferable vector encoding")
        if isinstance(fine_tuning, str) and fine_tuning not in ("joint", "frozen"):
            raise ValueError("AE fine_tuning must be 'joint', 'frozen' or a parameter selection callable")
        if fine_tuning is not None and not isinstance(fine_tuning, str) and not callable(fine_tuning):
            raise TypeError("fine_tuning must be a registered name or callable")
        options = dict(configuration or {})
        if architecture is None:
            self._preset = "modular"
            options["training"] = dict(options.get("training", {}), protocol="window_reconstruction")
        if pretrain_epochs is not None:
            options["pretrain_epochs"] = pretrain_epochs
        losses = dict(options.get("losses", {}))
        self._objective_objects = {}
        for slot, selection in (("pretraining", reconstruction_loss), ("supervised", regression_loss)):
            if isinstance(selection, str):
                losses[slot] = selection
            elif selection is not None:
                if not callable(selection):
                    raise TypeError("{} loss must be a registered name or callable".format(slot))
                key = "pretraining_loss" if slot == "pretraining" else "regression_loss"
                self._objective_objects[key] = selection
        if losses:
            options["losses"] = losses
        self._fine_tuning = fine_tuning
        super().__init__(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed, device=device,
                         window_size=window_size, feature_extractor=feature_extractor, encoder=encoder,
                         projector="original" if projector is None else projector, decoder=decoder,
                         regressor=regressor, overrides=options)

    def _stages(self, trainer):
        if self._preset == "cnn_autoencoder":
            return paired_reconstruction_plan(trainer)
        return window_reconstruction_plan(trainer)

    def _forecast(self, model, loader, scale, device):
        config = getattr(model, "rul_config", self._config)
        if config["training"].get("prediction") == "gaussian":
            return gaussian_forecast(model, loader, scale, device)
        return super()._forecast(model, loader, scale, device)

    def _initialize_network(self, config, loaders, device, extractor):
        if config["training"]["builder"] == "cnn_autoencoder":
            model, options = _initialize_paired_cnn(config, loaders, device, extractor)
        else:
            model, options = component_predictor(config, loaders, device, extractor)
        for role, objective in self._objective_objects.items():
            options[role] = objective.to(device) if isinstance(objective, nn.Module) else objective
        if self._fine_tuning == "frozen":
            options["fine_tuning_strategy"] = Frozen()
        elif self._fine_tuning == "joint":
            options["fine_tuning_strategy"] = Joint()
        elif self._fine_tuning is not None:
            options["fine_tuning_strategy"] = self._fine_tuning
        return model, options

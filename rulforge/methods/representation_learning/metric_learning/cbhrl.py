"""Learn BiLSTM representations with RUL-supervised contrastive regression."""
from rulforge.configs.model_configuration import resolve_option
from rulforge.methods._fitting import _FittableModel


from rulforge.components.generic.encoded_regressor import EncodedRegressor

import torch
from rulforge.components.generic.projectors import ProjectorPipeline
from rulforge.components._registry import (
    build_auxiliary,
    build_encoder,
    build_regressor,
    require_output,
)
from ._relational_plan import contrastive_plan


class CBHRL(_FittableModel):
    """Learn BiLSTM representations with RUL-supervised contrastive regression.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    encoder_hidden_dim : int or None
        Hidden width per direction of the default bidirectional LSTM.
    enc_hidden_dim : int or None
        Compatibility alias for ``encoder_hidden_dim``.
    encoder_layers : int or None
        Number of layers in the default recurrent encoder.
    enc_layers : int or None
        Compatibility alias for ``encoder_layers``.
    encoder_dropout : float or None
        Dropout probability in the default recurrent encoder.
    enc_dropout : float or None
        Compatibility alias for ``encoder_dropout``.
    projector_dim : int or None
        Dimension of the contrastive embedding.
    proj_dim : int or None
        Compatibility alias for ``projector_dim``.
    projector_hidden_dim : int or None
        Hidden width of the contrastive projection MLP.
    proj_mlp_hidden : int or None
        Compatibility alias for ``projector_hidden_dim``.
    regressor_hidden_dim : int or None
        First hidden width of the default regression head.
    reg_hidden_dim : int or None
        Compatibility alias for ``regressor_hidden_dim``.
    regressor_dropout : float or None
        Dropout probability in the default RUL prediction head.
    reg_dropout : float or None
        Compatibility alias for ``regressor_dropout``.
    regressor_activation : str or None
        Activation used between hidden layers of the regression head.
    reg_act : str or None
        Compatibility alias for ``regressor_activation``.
    tau : float or None
        Temperature of the supervised contrastive objective.
    pretrain_epochs : int or None
        Maximum number of epochs in the representation or initialization
        stage.
    pretrain_patience : int or None
        Number of epochs without validation improvement before stopping
        pretraining.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    max_grad_norm : float or None
        Maximum gradient norm used for gradient clipping.
    unfreeze_epoch : int or None
        Fine-tuning epoch at which pretrained encoder parameters become
        trainable.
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
    fine_tuning : callable or None
        Selects the neural parameters to optimize during supervised fine-
        tuning.
    """

    _validation_loader_index = 0

    _preset = "contrastive-loss"

    def __init__(self, *, evaluation_batch_size=None, enc_hidden_dim=None, enc_layers=None, enc_dropout=None,
                 proj_dim=None, proj_mlp_hidden=None, reg_hidden_dim=None, reg_dropout=None, reg_act=None,
                 tau=None, pretrain_epochs=None, pretrain_patience=None, early_stopping=None,
                 max_grad_norm=None, unfreeze_epoch=None, scheduler_factor=None, scheduler_patience=None,
                 scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder="original", projector="original",
                 regressor="original", fine_tuning=None,
                 encoder_hidden_dim=None, encoder_layers=None,
                 encoder_dropout=None, projector_dim=None,
                 projector_hidden_dim=None, regressor_hidden_dim=None,
                 regressor_dropout=None, regressor_activation=None):
        encoder_hidden_dim = resolve_option(encoder_hidden_dim, enc_hidden_dim, "encoder_hidden_dim", "enc_hidden_dim")
        encoder_layers = resolve_option(encoder_layers, enc_layers, "encoder_layers", "enc_layers")
        encoder_dropout = resolve_option(encoder_dropout, enc_dropout, "encoder_dropout", "enc_dropout")
        projector_dim = resolve_option(projector_dim, proj_dim, "projector_dim", "proj_dim")
        projector_hidden_dim = resolve_option(projector_hidden_dim, proj_mlp_hidden, "projector_hidden_dim", "proj_mlp_hidden")
        regressor_hidden_dim = resolve_option(regressor_hidden_dim, reg_hidden_dim, "regressor_hidden_dim", "reg_hidden_dim")
        regressor_dropout = resolve_option(regressor_dropout, reg_dropout, "regressor_dropout", "reg_dropout")
        regressor_activation = resolve_option(regressor_activation, reg_act, "regressor_activation", "reg_act")
        if fine_tuning is not None and not callable(fine_tuning):
            raise TypeError("fine_tuning must select trainable parameters")
        self._fine_tuning = fine_tuning
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                enc_hidden_dim=encoder_hidden_dim,
                enc_layers=encoder_layers,
                enc_dropout=encoder_dropout,
                proj_dim=projector_dim,
                proj_mlp_hidden=projector_hidden_dim,
                reg_hidden_dim=regressor_hidden_dim,
                reg_dropout=regressor_dropout,
                reg_act=regressor_activation,
                tau=tau,
                pretrain_epochs=pretrain_epochs,
                pretrain_patience=pretrain_patience,
                early_stopping=early_stopping,
                max_grad_norm=max_grad_norm,
                unfreeze_epoch=unfreeze_epoch,
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )

    def _stages(self, trainer):
        return contrastive_plan(trainer, self._fine_tuning)

    _network = EncodedRegressor

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        selections = config["architectures"]
        supplied = isinstance(selections["encoder"], torch.nn.Module)
        extractor = feature_extractor if supplied else None
        encoder = CBHRL._initialize_encoder(config, data.train[0], device, feature_extractor)
        selection = selections.get("projector", "original")
        if selection == "original":
            projector = build_auxiliary(
                selections["projection"], contract="contrastive_projection", input_dim=encoder.output_size,
                defaults=("contrastive_projection", dict(proj_dim=config["proj_dim"], hidden_dim=config["proj_mlp_hidden"])))
        else:
            projector = ProjectorPipeline(selection, input_kind="vector", input_size=encoder.output_size,
                                          source=type(encoder).__name__)
            if projector.output_kind not in (None, "vector"):
                raise ValueError("CBHRL SupCR requires a vector from its pretraining projector")
            projector.required_output_kind = "vector"

        width = config["reg_hidden_dim"]

        def readout_factory():
            return build_regressor(
                selections["regressor"], input_kind="vector",
                prediction_kind="point_vector", input_dim=encoder.output_size,
                defaults=("contrastive_mlp", dict(hidden_dims=(width, width // 2),
                                                 dropout=config["reg_dropout"], activation=config["reg_act"])))

        state = torch.get_rng_state()
        try:
            model = EncodedRegressor(encoder, readout_factory(), extractor,
                                     encoder_name="encoder", regressor_name="reg_head")
        finally:
            torch.set_rng_state(state)
        if selection != "original":
            model.projector = projector
        reset = None if isinstance(selections["regressor"], torch.nn.Module) else readout_factory
        return model, dict(pretraining_components=(projector, reset))

    @staticmethod
    def _initialize_encoder(config, loader, device, feature_extractor):
        sample, _ = next(iter(loader))
        selections = config["architectures"]
        channels = sample.shape[-1]
        if isinstance(selections["encoder"], torch.nn.Module) and feature_extractor is not None:
            channels, feature_extractor = feature_extractor.output_channels(channels), None
        encoder = build_encoder(
            selections["encoder"], input_dim=channels, feature_extractor=feature_extractor,
            defaults=("bidirectional_lstm", dict(hidden_dim=config["enc_hidden_dim"],
                                                 num_layers=config["enc_layers"], dropout=config["enc_dropout"]))).to(device)
        require_output(encoder, "vector")
        return encoder

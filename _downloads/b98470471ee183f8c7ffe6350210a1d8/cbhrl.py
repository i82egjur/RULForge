"""Learn BiLSTM representations with RUL-supervised contrastive regression."""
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
    """Learn BiLSTM representations with RUL-supervised contrastive regression."""

    _validation_loader_index = 0

    _preset = "contrastive-loss"

    def __init__(self, *, evaluation_batch_size=None, enc_hidden_dim=None, enc_layers=None, enc_dropout=None,
                 proj_dim=None, proj_mlp_hidden=None, reg_hidden_dim=None, reg_dropout=None, reg_act=None,
                 tau=None, pretrain_epochs=None, pretrain_patience=None, early_stopping=None,
                 max_grad_norm=None, unfreeze_epoch=None, scheduler_factor=None, scheduler_patience=None,
                 scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder="original", projector="original",
                 regressor="original", fine_tuning=None):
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
                enc_hidden_dim=enc_hidden_dim,
                enc_layers=enc_layers,
                enc_dropout=enc_dropout,
                proj_dim=proj_dim,
                proj_mlp_hidden=proj_mlp_hidden,
                reg_hidden_dim=reg_hidden_dim,
                reg_dropout=reg_dropout,
                reg_act=reg_act,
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

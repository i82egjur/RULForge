"""Supervised point RUL regression."""

from functools import partial

import numpy as np
from torch import nn

from rulforge.components._registry import build_decoder, build_encoder, require_output
from rulforge.components.direct_regression.architectures.convolutional import CNN, InceptionTime, MVCNN
from rulforge.components.direct_regression.architectures.graph import (
    ASTGCNN, DVGTformer, FCSTGNN, GRUCM, HAGCN, HierCorrPool,
    LOGO, RGCNU, STAGNN, STConv, STFA, STGNN,
)
from rulforge.components.direct_regression.architectures.recurrent import AttentionLSTM, CNLSTM, LSTM
from rulforge.components.direct_regression.architectures.transformer import GCUTransformer
from rulforge.methods._options import deprecated_selector
from rulforge.methods._fitting import _FittableModel
from rulforge.methods._prediction import gaussian_forecast, label_scale
from rulforge.core.training.validation import batch_mean
from rulforge.methods.direct_regression.supervised import gaussian_objective, point_objective, regression_stage
from rulforge.methods.direct_regression.validation import point_validation_score
from rulforge.methods._modular import component_predictor
from rulforge.methods.direct_regression.deterministic._graph import _initialize_graph
from rulforge.components.generic.training.standard import Standard


_GRAPH_NETWORKS = {
    "ASTGCNN": ASTGCNN, "DVGTformer": DVGTformer, "FC_STGNN": FCSTGNN, "GRU_CM": GRUCM,
    "HAGCN": HAGCN, "HierCorrPool": HierCorrPool, "LOGO": LOGO, "RGCNU": RGCNU,
    "STAGNN": STAGNN, "ST_Conv": STConv, "STFA": STFA, "STGNN": STGNN,
}
_ARCHITECTURES = {
    "lstm": LSTM, "vae": CNN, "attention": AttentionLSTM, "transformer": GCUTransformer,
    "CNLSTM": CNLSTM, "InceptionTime": InceptionTime, "MVCNN": MVCNN, **_GRAPH_NETWORKS,
}
_ARCHITECTURE_IDS = dict(
    {preset: preset.lower() for preset in _ARCHITECTURES},
    vae="cnn", InceptionTime="inception_time", HierCorrPool="hier_corr_pool",
)
_SELECTIONS = {name.casefold(): name for name in _ARCHITECTURES}
_SELECTIONS.update({network.__name__.casefold(): name for name, network in _ARCHITECTURES.items()})
_SELECTIONS.update({identifier: preset for preset, identifier in _ARCHITECTURE_IDS.items()})
_SELECTIONS.update(cnnrul="vae", recurrentrul="lstm", encoderdecoder="attention",
                   gcu_transformer="transformer")


class DirectRegression(_FittableModel):
    """Fit point RUL predictions using a complete network or composable components.

    A named architecture selects the corresponding training and input preparation.
    A custom architecture is a PyTorch module mapping time-major windows to one point
    per window. A registered graph module supplied by object retains its graph
    input layout and regularization. With separate components, the default
    encoder is a stacked LSTM and the default regressor is an MLP.

    Parameters
    ----------
    architecture : str or torch.nn.Module, optional
        Complete point architecture, supplied by preset name or as an
        initialized network. Use this independently of the component options.
    encoder : str, mapping or torch.nn.Module, optional
        Representation network for the composed point predictor.
    model : str or torch.nn.Module, optional
        Deprecated alias for architecture.
    backbone : str, mapping or torch.nn.Module, optional
        Deprecated alias for encoder.
    projector : str, sequence or torch.nn.Module, optional
        Representation selection or transformation before the regressor.
        None preserves the encoder's original readout.
    regressor : str, mapping or torch.nn.Module, optional
        Compatible head producing one point estimate per eligible window.
    epochs : int, optional
        Maximum epochs for the supervised stage.
    batch_size : int, optional
        Number of observations per training batch.
    learning_rate : float, optional
        Optimizer learning rate when using the preset's optimization policy.
    lr : float or None, optional
        Historical spelling of learning_rate for existing callers.
    seed : int or None, optional
        Random seed for initialization and sampling.
    device : str or torch.device, optional
        Device on which to fit and predict.
    window_size : int, optional
        Number of rows per window when supplying raw sensor histories.
    feature_extractor : torch.nn.Module, optional
        Transform applied to incoming windows before a compatible encoder.
    configuration : mapping, optional
        Overrides for the selected preset's settings.
    optimization : object, optional
        Optimization policy providing configure and update methods.

    Notes
    -----
    This is a supervised estimator with architecture-specific objectives.
    The input consists of float windows shaped (batch, time, channels) or
    ordered per-asset arrays. Prediction returns one estimate per eligible
    window in the original RUL units under the y_pred key.
    """

    def __init__(self, architecture=None, *, encoder=None, projector=None, regressor=None,
                 epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, configuration=None, optimization=None,
                 model=None, backbone=None):
        architecture = deprecated_selector(architecture, model, "architecture", "model")
        encoder = deprecated_selector(encoder, backbone, "encoder", "backbone")
        if optimization is not None and not all(callable(getattr(optimization, name, None))
                                                for name in ("configure", "update")):
            raise TypeError("optimization must provide configure and update")
        self._optimization = optimization
        if architecture is not None and any(part is not None for part in (encoder, projector, regressor)):
            raise ValueError("Supply either architecture or encoder, projector and regressor components")
        if architecture is not None and not isinstance(architecture, (str, nn.Module)):
            raise TypeError("architecture must be a registered architecture name or a torch.nn.Module")
        self._complete_model = architecture if isinstance(architecture, nn.Module) else None
        self._preset = "modular"
        if isinstance(architecture, str):
            self._preset = _SELECTIONS.get(architecture.casefold())
            if self._preset is None:
                raise ValueError("Unknown complete point architecture {!r}. Choose from {}".format(
                    architecture, ", ".join(sorted(_ARCHITECTURE_IDS.values()))))
        elif self._complete_model is not None:
            self._preset = next((name for name, network in _GRAPH_NETWORKS.items()
                                 if isinstance(architecture, network)), "modular")
        if self._complete_model is not None and feature_extractor is not None and self._preset == "modular":
            raise ValueError("Include feature extraction in the supplied complete model")
        super().__init__(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed, device=device,
                         window_size=window_size, feature_extractor=feature_extractor, encoder=encoder,
                         projector="original" if projector is None else projector, regressor=regressor,
                         overrides=configuration)
        if self._config["training"]["objective"] == "gaussian":
            raise ValueError("DirectRegression requires a point prediction objective")

    @staticmethod
    def _stages(trainer):
        config, data = trainer.hyperparameters, trainer.loaders
        profile = config["training"]
        graph = profile["sampling"] == "graph"
        cnn = profile["objective"] == "cnn_rul"
        train = data.training_batches if graph else data.train
        valid = data.validation_batches if graph else data.validation
        scale = 1. if graph or cnn or data.scale is None else data.scale
        epochs = config["graph_training"]["num_epochs"] if graph else config["epochs"]

        objective = partial(point_objective, loss=trainer.regression_loss)
        if cnn:
            def objective(model, batch):
                x, y = batch
                prediction = model(x)
                return trainer.regression_loss(prediction, model.align_targets(prediction, y))
        elif graph:
            objective = lambda model, batch: model.loss(*batch)
        elif profile["objective"] == "gaussian":
            objective = partial(gaussian_objective, loss=trainer.regression_loss)

        if profile.get("regularization"):
            regularizers = [module.regularization_loss for module in trainer.model.modules()
                            if callable(getattr(module, "regularization_loss", None))]
            unregularized = objective

            def objective(model, batch, **kwargs):
                return unregularized(model, batch, **kwargs) + sum(penalty() for penalty in regularizers)

        criterion = trainer.validation_loss
        reduction = profile.get("validation")
        if reduction == "objective":
            validation_objective = partial(objective, loss=criterion) if criterion is not None else objective
            validate = batch_mean(valid, validation_objective, trainer.device, weighted=True)
        elif reduction == "batch_mean":
            validate = batch_mean(valid, partial(point_objective, loss=criterion), trainer.device, scale)
        else:
            validate = partial(point_validation_score, loader=valid, scale=scale,
                               device=trainer.device, criterion=criterion)

        frozen = profile.get("builder") == "component_predictor" and profile["fine_tuning"] == "frozen"
        start_epoch = (lambda _: trainer.encoder.eval()) if frozen else None
        return (), (regression_stage(trainer, objective, validate, train=train,
                                    epochs=epochs, start_epoch=start_epoch),)

    def _prediction_data(self, trainer, runs, targets):
        if self._preset in _GRAPH_NETWORKS:
            runs = [run[-1:] if len(target) == 1 else run for run, target in zip(runs, targets)]
            return {"samples": np.concatenate(runs),
                    "labels": np.concatenate(targets) / label_scale(trainer.loaders.scale)}
        return super()._prediction_data(trainer, runs, targets)

    def _forecast(self, model, loader, scale, device):
        config = getattr(model, "rul_config", self._config)
        if config["training"].get("prediction") == "gaussian":
            # Benchmark adapters also use this stage for configured Gaussian heads.
            return gaussian_forecast(model, loader, scale, device)
        if isinstance(loader, dict) and self._preset in _GRAPH_NETWORKS:
            from rulforge.data.sampling.gnn_preprocess import graph_loader

            loader = graph_loader(loader["samples"], loader["labels"], batch_size=config["evaluation_batch_size"])
        return super()._forecast(model, loader, scale, device)

    def _initialize_network(self, config, loaders, device, feature_extractor):
        if self._preset in _GRAPH_NETWORKS:
            model, options = _initialize_graph(config, loaders, device, feature_extractor,
                                               network=_GRAPH_NETWORKS[self._preset], model=self._complete_model)
        elif self._complete_model is not None:
            model, options = self._complete_model, {}
        elif self._preset == "modular":
            model, options = component_predictor(config, loaders, device, feature_extractor, allow_channel_first=True)
        else:
            model, options = self._initialize_preset(config, loaders, feature_extractor)
        if self._optimization is not None:
            options["optimization_strategy"] = self._optimization
        return model, options

    def _initialize_preset(self, config, loaders, feature_extractor):
        network = _ARCHITECTURES[self._preset]
        sample = next(iter(loaders.train))[0]
        if sample.dim() != 3:
            raise ValueError("Complete point networks require (batch, time, channels) windows")
        length, channels = sample.shape[1:]
        selections = config["architectures"]
        if network is CNN:
            return _initialize_cnn(config, length, channels, feature_extractor)
        architecture = config["architecture"]
        if network is LSTM:
            return network(input_size=channels, selections=selections,
                           feature_extractor=feature_extractor, **architecture), {}
        if network is GCUTransformer:
            return network(seq_size=length, in_chans=channels, selections=selections,
                           feature_extractor=feature_extractor, **architecture), {}
        shape = (length, channels) if feature_extractor is None else feature_extractor.output_shape(length, channels)
        if network is AttentionLSTM:
            return _initialize_attention(selections, architecture, shape, channels, feature_extractor), {}
        return network(input_shape=shape, feature_extractor=feature_extractor,
                       encoder=selections["encoder"], regressor=selections["regressor"],
                       projector=selections.get("projector", "original"), **architecture), {}


def _initialize_cnn(config, length, channels, feature_extractor):
    model = CNN(
        in_channels=channels, seq_len=length, lr=config["lr"], encoder=config["encoder"],
        feature_extractor=feature_extractor, selections=config["architectures"], normalize_embeddings=True,
        **{key: config[key] for key in ("num_layers", "kernel_size", "base_filters", "latent_dim", "dropout")},
    )
    return model, dict(
        optimization_strategy=Standard(lambda _: model.configure_optimizers()),
        fine_tuning_strategy=lambda net: list(net.encoder.parameters()) + list(net.regressor.parameters()),
    )


def _initialize_attention(selections, architecture, shape, channels, feature_extractor):
    length, input_size = shape
    recurrent = {key: architecture[key] for key in ("num_layers", "hidden_dim")}
    encoder = build_encoder(selections["encoder"], input_dim=input_size, defaults=("lstm_state", recurrent))
    require_output(encoder, "lstm_state")
    decoder = build_decoder(
        selections["decoder"], input_kind="lstm_state", input_size=input_size,
        num_layers=encoder.num_layers, num_hidden=encoder.output_size, seq_len=length,
        regressor=selections["regressor"],
        defaults=("seq2seq_lstm", dict(attention_size=channels * architecture["attention_multiplier"])),
    )
    return AttentionLSTM(encoder=encoder, decoder=decoder, input_size=channels,
                          feature_extractor=feature_extractor, projector=selections.get("projector", "original"),
                          feature_attention_size=architecture["feature_attention_size"])

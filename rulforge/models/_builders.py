"""Instantiate registry components at the boundary of the training framework."""
from functools import partial
from types import MappingProxyType

import torch

from rulforge.architectures.registry import build_decoder, build_encoder, require_output
from ._networks import build_architecture
from ._modular import component_predictor
from rulforge.losses import stage_loss

from rulforge.trainers.strategies.optimization import Standard


def catalog_model(config, data, device, feature_extractor):
    from rulforge.architectures.registry import selection_name

    sample = next(iter(data.train))[0]
    if sample.dim() != 3:
        raise ValueError("CeRULEo methods require windows shaped (batch, time, channels)")
    shape = tuple(sample.shape[1:])
    if feature_extractor is not None:
        shape = feature_extractor.output_shape(*shape)
    selection = config["architectures"]["model"]
    name = selection_name(selection)
    return build_architecture(selection, contract=name, input_shape=shape,
                              defaults=(name, config["architecture"]),
                              encoder=config["architectures"]["encoder"],
                              regressor=config["architectures"]["regressor"],
                              feature_extractor=feature_extractor), {}


def recurrent(config, data, device, feature_extractor):
    sample, _ = next(iter(data.train))
    length, channels = sample.shape[1:]
    contract = config["training"]["builder"]
    dimensions = {
        "recurrent_rul": dict(input_size=channels),
        "bayesian_rul": dict(input_dim=channels, seq_len=length),
        "nahuel_rvae": dict(input_dim=channels),
        "gated_transformer": dict(seq_size=length, in_chans=channels),
    }[contract]
    selections = config["architectures"]
    model = build_architecture(
        selections["model"], contract=contract, selections=selections,
        defaults=(contract, config["architecture"]), feature_extractor=feature_extractor, **dimensions)
    return model, {}


def seq2seq(config, data, device, feature_extractor):
    sample, _ = next(iter(data.train))
    length, channels = sample.shape[1:]
    input_size = channels
    if feature_extractor is not None:
        length, input_size = feature_extractor.output_shape(length, channels)
    selections, arch = config["architectures"], config["architecture"]
    encoder = build_encoder(selections["encoder"], input_size=input_size,
                            defaults=("seq2seq_lstm", dict(num_layers=arch["num_layers"],
                                                           num_hiddem=arch["hidden_dim"])))
    require_output(encoder, "lstm_state")
    decoder = build_decoder(
        selections["decoder"], input_kind="lstm_state", input_size=input_size,
        num_layers=encoder.num_layers, num_hidden=encoder.output_size, seq_len=length,
        regressor=selections["regressor"],
        defaults=("seq2seq_lstm", dict(attention_size=channels * arch["attention_multiplier"])))
    model = build_architecture(selections["model"], contract="seq2seq", encoder=encoder, decoder=decoder,
                            input_size=channels, feature_extractor=feature_extractor,
                            defaults=("seq2seq", dict(feature_attention_size=arch["feature_attention_size"])))
    return model, {}


def cnn(config, data, device, feature_extractor):
    sample, _ = next(iter(data.train))
    length, channels = sample.shape[1:]
    selections = config["architectures"]
    model = build_architecture(
        selections["model"], contract="cnn_baseline",
        defaults=("cnn_baseline", {key: config[key] for key in
                                  ("num_layers", "kernel_size", "base_filters", "latent_dim", "dropout")}),
        in_channels=channels, seq_len=length, lr=config["lr"], encoder=config["encoder"],
        feature_extractor=feature_extractor, selections=selections, normalize_embeddings=True)
    return model, dict(
        optimization_strategy=Standard(lambda _: model.configure_optimizers()),
        fine_tuning_strategy=lambda net: list(net.encoder.parameters()) + list(net.regressor.parameters()))


def graph(config, data, device, feature_extractor):
    from ._graph import build_graph_algorithm, fix_randomness

    fix_randomness(config["graph_seed"])
    contract = config["training"]["graph_contract"]
    model = build_graph_algorithm(data.train, contract, config, device, feature_extractor)
    return model, dict(regression_loss=model.objective,
                       optimization_strategy=Standard(lambda _: model.optimizer))


def distillation(config, data, device, feature_extractor):
    channels = next(iter(data.train))[0].shape[-1]
    selections, arch = config["architectures"], config["architecture"]

    def build(role, encoder, regressor):
        return build_architecture(
            selections[role], contract=role, defaults=(role, arch[role]),
            input_dim=channels, feature_extractor=feature_extractor,
            encoder=selections[encoder], regressor=selections[regressor])

    teacher = build("teacher", "teacher_encoder", "teacher_regressor")
    # Keep construction of the student after the teacher pass, as in the original run.
    def student_factory():
        return build("student", "encoder", "regressor")

    cpu_state = torch.get_rng_state()
    try:
        student = student_factory()
    finally:
        torch.set_rng_state(cpu_state)
    return student, dict(pretraining_components=(
        teacher, stage_loss(config, "teacher", device), stage_loss(config, "distillation", device), student_factory))


def recurrent_autoencoder(config, data, device, feature_extractor):
    from rulforge.architectures.registry import build_regressor
    from .rvae import RecurrentVAE

    sample = next(iter(data.train))[0]
    seq_len, channels = sample.shape[1:]
    arch, selections = config["architecture"], config["architectures"]
    encoder = build_encoder(selections["encoder"], input_dim=channels, seq_len=seq_len,
                            feature_extractor=feature_extractor, defaults=("gaussian_lstm", arch["encoder"]))
    require_output(encoder, "normal")
    decoder = build_decoder(selections["decoder"], input_kind="vector", latent_dim=encoder.output_size,
                            seq_len=encoder.seq_len, output_dim=encoder.input_size,
                            defaults=("recurrent", arch["decoder"]))
    readout = build_regressor(selections["regressor"], input_kind="vector", prediction_kind="point_column",
                              input_dim=encoder.output_size, defaults=("affine", arch["regressor"]))
    return RecurrentVAE(encoder, decoder, regressor=readout), {}


def koopman_vae(config, data, device, feature_extractor):
    from rulforge.architectures.registry import build_regressor
    from .koopman_vae import TFKVAE

    sample = next(iter(data.train))[0]
    seq_len, channels = sample.shape[1:]
    arch, selections = config["architecture"], config["architectures"]
    encoder = build_encoder(selections["encoder"], input_dim=channels, seq_len=seq_len,
                            feature_extractor=feature_extractor, defaults=("gaussian_lstm", arch["encoder"])).to(device)
    require_output(encoder, "normal")
    readout = build_regressor(selections["regressor"], input_dim=arch["koopman_dim"], input_kind="vector",
                              prediction_kind="point_column", defaults=("koopman_mlp", arch["regressor"]))
    return TFKVAE(encoder=encoder, regressor=readout, latent_dim=encoder.output_size,
                  koopman_dim=arch["koopman_dim"], selections=selections), {}


def conditional(config, data, device, feature_extractor):
    from rulforge.trainers.strategies.fine_tuning import FINE_TUNING

    sample = next(iter(data.train[0]))[0]
    selections = config["architectures"]
    contract, arch = config["training"]["builder"], config["architecture"]
    corrected = contract == "corrected_cvae"
    dimensions = dict(input_dim=sample.shape[-1]) if corrected else dict(input_size=sample.shape[-1])
    if not corrected:
        arch = dict(arch, hidden_dim=config["hidden_dim"])
    model = build_architecture(selections["model"], contract=contract, defaults=(contract, arch),
                        feature_extractor=feature_extractor, selections=selections, **dimensions)
    selection = FINE_TUNING["selected"]((model.encoder_l, model.regressor) if corrected else (model.readout,),
                                      (model.encoder_u, model.decoder) if corrected else
                                      (model.encoder_l, model.encoder_u, model.decoder))
    return model, dict(fine_tuning_strategy=selection)


def sequential(config, data, device, feature_extractor):

    sample = next(iter(data.train[0]))[0]
    selections = config["architectures"]
    model = build_architecture(selections["model"], contract="sequential_vae",
                        defaults=("sequential_vae", config["architecture"]), input_dim=sample.shape[-1],
                        feature_extractor=feature_extractor, selections=selections)
    return model, {}


def health_indicator(config, data, device, feature_extractor):
    from .similarity import make_hidden_dims, pick_num_heads

    sample = next(iter(data.train))[0]
    input_dim = sample.size(2)
    channels = feature_extractor.output_channels(input_dim) if feature_extractor is not None else input_dim
    arch, selections = config["architecture"], config["architectures"]
    dims = make_hidden_dims(channels, arch["min_dim"], arch["reduction_factor"])
    heads = pick_num_heads(channels, arch["max_heads"])
    model = build_architecture(selections["model"], contract="similarity_autoencoder", input_dim=input_dim,
                        feature_extractor=feature_extractor, selections=selections,
                        defaults=("similarity_autoencoder", dict(hidden_dims=dims or [channels],
                                                                 num_heads=heads, dropout=arch["dropout"])))
    return model, {}


def paired_cnn(config, data, device, feature_extractor):

    if config["encoder"] != "cnn":
        raise ValueError("Paired CNN pretraining requires the configured CNN encoder")
    _, supervised = data.train
    sample = next(iter(supervised))[0]
    length, channels = sample.shape[1:]
    selections = config["architectures"]
    architecture = dict(in_channels=channels, seq_len=length, feature_extractor=feature_extractor,
                        **{key: config[key] for key in ("num_layers", "kernel_size", "base_filters",
                                                        "latent_dim", "dropout")})
    procedure = config["training"]["builder"]
    model = build_architecture(selections["model"], contract="cnn_baseline", selections=selections,
                               normalize_embeddings=procedure != "rbm", **architecture).to(device)
    if procedure == "rbm":
        representation = build_encoder(
            selections["pretrainer"], channels=model.in_channels, feature_extractor=feature_extractor,
            defaults=("convolutional_rbm", dict(filters=config["base_filters"]))).to(device)
        require_output(representation, "feature_map")
        if model.encoder.layers[0].weight.shape != representation.interaction.weight.shape:
            raise ValueError("RBM filters must match the CNN convolution for weight transfer")
    elif procedure == "pair_encoder":
        representation = build_architecture(selections["pretrainer"], contract="pair_encoder",
                                         encoder=model.encoder, feature_extractor=feature_extractor,
                                         channels=model.in_channels)
    else:
        representation = build_architecture(selections["pretrainer"], contract="cnn_autoencoder", selections=selections,
                                     domain_tradeoff=config["domain_tradeoff"], **architecture)
        if config["domain_tradeoff"] > 0 and representation.domain_disc is None:
            raise ValueError("Positive domain tradeoff requires a domain discriminator")
    return model, dict(pretraining_components=representation)


def siamese(config, data, device, feature_extractor):

    (sample, _), _ = next(iter(data.train))
    model = build_architecture(config["architectures"]["model"], contract="siamese",
                        defaults=("siamese", config["architecture"]), in_channels=sample.size(-1),
                        feature_extractor=feature_extractor, selections=config["architectures"])
    return model, {}


def contrastive_encoder(config, loader, device, feature_extractor):
    sample, _ = next(iter(loader))
    selections = config["architectures"]
    encoder = build_encoder(
        selections["encoder"], input_dim=sample.shape[-1], feature_extractor=feature_extractor,
        defaults=("bidirectional_lstm", dict(hidden_dim=config["enc_hidden_dim"],
                                             num_layers=config["enc_layers"], dropout=config["enc_dropout"]))).to(device)
    require_output(encoder, "vector")
    return encoder


def legacy_temporal(config, data, device, feature_extractor):
    from rulforge.trainers.strategies.fine_tuning import FINE_TUNING

    encoder = contrastive_encoder(config, data.train[0], device, feature_extractor)
    selections = config["architectures"]
    if not hasattr(encoder, "sequence"):
        raise ValueError("Temporal pooling requires an encoder exposing its full sequence")
    model = build_architecture(selections["model"], contract="temporal_pooling_rul", encoder=encoder,
                        regressor=selections["regressor"], defaults=("temporal_pooling_rul",
                        dict(hidden_dim=config["reg_hidden_dim"], dropout=config["reg_dropout"])))
    return model, dict(pretraining_parameter_selection=FINE_TUNING["joint"](),
                       fine_tuning_strategy=FINE_TUNING["selected"]((model,), (encoder,)))


def contrastive_views(config, data, device, feature_extractor):
    from rulforge.architectures.compositions import EncodedRegressor
    from rulforge.architectures.registry import build_regressor

    encoder = contrastive_encoder(config, data.train[0], device, feature_extractor)
    projector = build_architecture(
        config["architectures"]["projection"], contract="contrastive_projection", input_dim=encoder.output_size,
        defaults=("contrastive_projection", dict(proj_dim=config["proj_dim"], hidden_dim=config["proj_mlp_hidden"])))

    def readout_factory():
        return build_regressor(
            config["architectures"]["regressor"], input_kind="vector",
            prediction_kind="point_vector", input_dim=encoder.output_size,
            defaults=("contrastive_mlp", dict(hidden_dim=config["reg_hidden_dim"],
                                             dropout=config["reg_dropout"], activation=config["reg_act"])))

    state = torch.get_rng_state()
    try:
        model = EncodedRegressor(encoder, readout_factory(),
                                 encoder_name="encoder", regressor_name="reg_head")
    finally:
        torch.set_rng_state(state)
    return model, dict(pretraining_components=(projector, readout_factory))


def contrastive_anchor(config, data, device, feature_extractor):

    channels = next(iter(data.train[0]))[0].shape[-1]
    dimensions = dict(hidden_size1=config["h1"], hidden_size2=config["h2"], dense_size1=config["d1"],
                      dense_size2=config["d2"], dropout=config["dropout"])
    model = build_architecture(config["architectures"]["model"], contract="recurrent_rul",
                        defaults=("recurrent_rul", dimensions), input_size=channels,
                        feature_extractor=feature_extractor, selections=config["architectures"])
    return model, {}


def koopman(config, data, device, feature_extractor):

    sample = next(iter(data.train[0]))["x0"]
    length, channels = sample.shape[-2:]
    params = dict(config["architecture"], device=str(device), lr=config["lr"],
                  weight_decay=config["weight_decay"], early_stopping=config["early_stopping"],
                  window_size=length, horizon=data.train[0].horizon,
                  indim=length * channels, outdim=length * channels, n_epochs=config["epochs"],
                  n_features=channels)
    selections = config["architectures"]
    return build_architecture(selections["model"], contract="koopman", params=params,
                       feature_extractor=feature_extractor, selections=selections), {}


def adversarial(config, data, device, feature_extractor):
    from rulforge.losses import stage_options
    from rulforge.trainers.strategies.optimization import Alternating, OPTIMIZERS, SCHEDULERS

    sample = next(iter(data.train[0]))[0]
    length, channels = sample.shape[1:]
    selections = config["architectures"]
    model = build_architecture(selections["model"], contract="gan", defaults=("gan", config["architecture"]),
                        input_dim=channels, seq_len=length, feature_extractor=feature_extractor, selections=selections)
    strategy = Alternating(
        partial(OPTIMIZERS["adam"], lr=config["lr"], weight_decay=config["weight_decay"]),
        model.discriminator, model.generator, partial(SCHEDULERS["plateau"], **config["scheduler"]),
        config["objective"]["grad_clip"])
    return model, dict(optimization_strategy=strategy,
                       generated_weight=stage_options(config, "censored")[1]["generated_weight"])


def stochastic_temporal(config, data, device, feature_extractor):
    from rulforge.architectures.registry import build_regressor
    from rulforge.architectures.compositions import DiffusionRegressor

    sample = next(iter(data.train[0]))[0]
    selections = config["architectures"]
    encoder = build_encoder(selections["encoder"], input_dim=sample.shape[-1], seq_len=None,
                            feature_extractor=feature_extractor,
                            defaults=("diffusion_lstm", config["architecture"]["encoder"])).to(device)
    require_output(encoder, "diffusion")

    def head():
        return build_regressor(selections["regressor"], input_kind="diffusion",
                               prediction_kind="normal", input_dim=encoder.output_size)

    state = torch.get_rng_state()
    try:
        model = DiffusionRegressor(encoder, head())
    finally:
        torch.set_rng_state(state)
    context = dict(latent_dim=encoder.output_size)
    return model, dict(pretraining_components=head,
                       loss_context=context)


def ranking(config, data, device, feature_extractor):
    from .proposal import RankingWrapper

    sample = next(iter(data.train[1]))[0]
    length, channels = sample.shape[1:]
    selections = config["architectures"]
    encoder = build_encoder(selections["encoder"], input_dim=channels, seq_len=length,
                            feature_extractor=feature_extractor,
                            defaults=("ranking_lstm", config["architecture"]["encoder"]))
    require_output(encoder, "ranking_sequence")
    if not callable(getattr(encoder, "prepare_input", None)):
        raise ValueError("Ranking requires an encoder that can reuse pre-extracted inputs")
    for module in config["training"]["unfreeze"]:
        if not isinstance(getattr(encoder, module, None), torch.nn.Module):
            raise ValueError("Ranking encoder is missing unfreeze target " + module)
    model = build_architecture(selections["model"], contract="ranking_rul", emb_dim=encoder.output_size,
                        encoder=encoder, regressor=selections["regressor"],
                        defaults=("ranking_rul", config["architecture"]["regressor"]))
    return model, dict(pretraining_components=lambda: RankingWrapper(encoder, selections["ranking_head"]))


def gaussian_rul(config, data, device, feature_extractor):
    from copy import deepcopy

    from rulforge.models.bayesrul import DeepEnsemble
    from rulforge.trainers.base import BaseTrainer
    from rulforge.trainers.strategies.optimization import optimization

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
        if copy_components:
            encoder, regressor, extractor = deepcopy((encoder, regressor, extractor))
        return build_architecture(selections["model"], contract="gaussian_rul", input_shape=shape,
                                  defaults=("gaussian_rul", config["architecture"]),
                                  encoder=encoder, regressor=regressor, feature_extractor=extractor,
                                  method="hnn" if method == "de" else method,
                                  posterior=settings["posterior"])

    if method != "de":
        return member(), options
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


BUILDERS = MappingProxyType({
    "catalog_model": catalog_model,
    "component_predictor": component_predictor,
    "gaussian_rul": gaussian_rul,
    "recurrent_rul": recurrent,
    "bayesian_rul": recurrent,
    "nahuel_rvae": recurrent,
    "gated_transformer": recurrent,
    "seq2seq": seq2seq,
    "cnn_baseline": cnn,
    "graph": graph,
    "distillation": distillation,
    "recurrent_autoencoder": recurrent_autoencoder,
    "koopman_vae": koopman_vae,
    "cvae_rul": conditional,
    "corrected_cvae": conditional,
    "sequential_vae": sequential,
    "health_indicator": health_indicator,
    "rbm": paired_cnn,
    "pair_encoder": paired_cnn,
    "cnn_autoencoder": paired_cnn,
    "siamese": siamese,
    "legacy_temporal": legacy_temporal,
    "contrastive_views": contrastive_views,
    "contrastive_anchor": contrastive_anchor,
    "koopman": koopman,
    "gan": adversarial,
    "stochastic_temporal": stochastic_temporal,
    "ranking": ranking,
})

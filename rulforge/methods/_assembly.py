"""Assemble the training engine for a method and its sensor partitions."""
import torch

from rulforge.core.training.seed import seed_training
from rulforge.core.device import select_device

from rulforge.components._loss_registry import stage_loss
from rulforge.methods._experiment import BaseTrainer
from rulforge.components.representation_learning.fine_tuning import Frozen, Joint
from rulforge.components.generic.training.standard import optimization
from rulforge.data.sampling.loader_partitions import LoaderPartitions, graph_batches
from rulforge.data.sampling.registry import build_sampling


def make_trainer(name, config, data, device=None, feature_extractor=None, random_seed=None,
                 dataset=None, sampling=None, encoder=None, regressor=None, loss=None, trainer_class=None,
                 *, initialize_network, stages, forecast=None):
    profile = config["training"]
    sampling = sampling or build_sampling(profile["sampling"], config, data)
    device = select_device(device or None)
    loaders = sampling(data)
    if not isinstance(loaders, LoaderPartitions):
        raise TypeError("Sampling must return LoaderPartitions")
    graph = profile["sampling"] == "graph"
    if graph:
        graph_batches(loaders, config["graph_batch_size"])
    else:
        if random_seed is None and "initial_torch_seed" in profile:
            torch.manual_seed(profile["initial_torch_seed"])
        seed_training(random_seed)
        if random_seed is not None:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    build_config = config
    components = {role: value for role, value in (("encoder", encoder), ("regressor", regressor))
                  if value is not None}
    if components:
        if profile["builder"] not in ("recurrent_rul", "catalog_model", "gaussian_rul", "component_predictor"):
            raise ValueError("This builder does not accept custom encoder or regressor instances")
        build_config = dict(config, architectures=dict(config["architectures"], **components))
    model, options = initialize_network(build_config, loaders, device, feature_extractor)
    loss_context = options.pop("loss_context", {})
    injected_loss = loss is not None
    model_loss = options.pop("regression_loss", None)
    if model_loss is not None:
        if loss is not None:
            raise ValueError("This method assembles its supervised loss inside the model. Use a loss selection.")
        loss = model_loss
    if loss is None:
        loss = stage_loss(config, "supervised", device)
    if "optimization_strategy" not in options:
        opt = config["graph_training"] if graph else config
        options["optimization_strategy"] = optimization(
            config, weight_decay=opt.get("weight_decay"), scheduler=profile.get("scheduler"),
            clip=config.get("max_grad_norm"), skip_singletons=profile.get("skip_singletons", False),
            optimizer=profile.get("optimizer", "adam"), options=config.get("optimizer"))
    options.setdefault("stages", stages)
    if "validation" in config["losses"]:
        options.setdefault("validation_loss", stage_loss(config, "validation", device))
    if "representation_loss" in profile:
        stage = profile["representation_loss"]
        criterion = (loss if injected_loss and stage == "supervised"
                     else stage_loss(config, stage, device, **loss_context))
        options.setdefault("pretraining_loss", criterion)
    options.setdefault("auxiliary_losses", {
        stage: stage_loss(config, stage, device, **loss_context) for stage in profile.get("auxiliary_losses", [])})
    if "fine_tuning_strategy" not in options:
        if profile.get("fine_tuning") == "frozen":
            if getattr(model, "encoder", None) is None or getattr(model, "regressor", None) is None:
                raise ValueError("Frozen tuning requires separate encoder and regressor modules")
            options["fine_tuning_strategy"] = Frozen()
        else:
            options["fine_tuning_strategy"] = Joint()
    model.rul_config = dict(config, feature_extraction_enabled=feature_extractor is not None)
    if feature_extractor is not None:
        model.rul_config["feature_extractor"] = getattr(feature_extractor, "rul_config", None)
    model.rul_seed = random_seed if random_seed is not None else config.get("graph_seed")
    trainer_type = trainer_class or BaseTrainer
    trainer = trainer_type(
        model=model, regression_loss=loss, data=data, sampling_strategy=sampling,
        hyperparameters=config, device=device, model_name=name, random_seed=model.rul_seed,
        dataset_name=dataset, forecast=forecast, **options)
    trainer._seeded = True  # Assembly seeds before model construction.
    trainer.loaders = loaders
    return trainer

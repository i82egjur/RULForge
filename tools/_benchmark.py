"""Preset and dataset adapters for historical benchmark scripts."""
from typing import Optional, Tuple

import torch

from rulforge.architectures.registry import AUXILIARIES, DECODERS, ENCODERS, REGRESSORS
from rulforge.architectures.projector.pipeline import _NAMED_PROJECTORS
from benchmarks.datasets.configuration import load_config, ncmapss_benchmark_config, normalize_dataset
from rulforge.configs import BAYESRUL_METHODS, read_overrides
from rulforge.configs._model_names import HISTORICAL_METHODS, PUBLIC_METHODS, resolve_method
from rulforge.data import FeatureExtractor, SensorPartitions
from rulforge.training import BaseTrainer
from rulforge.core.device import select_device

from rulforge.training._assembly import make_trainer as _make_trainer
from rulforge.models.catalog import ModelCatalog


def make_trainer(name, config, data, *args, **kwargs):
    """Attach benchmark settings to the model's normal training preparation."""
    if name == "modular":
        from rulforge.models._modular import component_predictor
        initialize = component_predictor
    elif name == "temporal_loss":
        from rulforge.models.temporal.diffusion import _initialize_temporal_model
        initialize = _initialize_temporal_model
    else:
        model = ModelCatalog._model_class(None, name)()
        initialize = model._initialize_network
    return _make_trainer(name, config, data, *args, initialize_network=initialize, **kwargs)


def available_methods(*, include_hidden=False) -> Tuple[str, ...]:
    return HISTORICAL_METHODS if include_hidden else PUBLIC_METHODS


def available_architectures(role: Optional[str] = None):
    catalogs = dict(encoder=ENCODERS, regressor=REGRESSORS, decoder=DECODERS,
                    projector=_NAMED_PROJECTORS,
                    auxiliary=AUXILIARIES, model=HISTORICAL_METHODS)
    if role is None:
        return {name: tuple(sorted(catalog)) for name, catalog in catalogs.items()}
    if role not in catalogs:
        raise ValueError("Unknown architecture role {!r}. Choose from {}".format(role, ", ".join(catalogs)))
    return tuple(sorted(catalogs[role]))


def experiment(method: str = "lstm", dataset: Optional[str] = None, *, overrides=None,
               seed: Optional[int] = 0, device=None, partitions: Optional[SensorPartitions] = None,
               encoder=None, regressor=None, loss=None, feature_extractor=None,
               sampling=None, trainer_class=None, variant=None) -> BaseTrainer:
    preset = resolve_method(method, variant)
    device = select_device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu' or check the NVIDIA driver.")
    supplied_partitions = partitions is not None
    if partitions is not None and not isinstance(partitions, SensorPartitions):
        raise TypeError("partitions must be a SensorPartitions instance")
    dataset = normalize_dataset(dataset)
    if partitions is not None and partitions.dataset is not None:
        partition_dataset = normalize_dataset(partitions.dataset)
        if dataset is not None and dataset != partition_dataset:
            raise ValueError("Dataset must match the supplied partitions")
        dataset = partition_dataset
    if partitions is None:
        dataset = dataset or ("NCMAPSS" if preset in BAYESRUL_METHODS else "FD001")

    custom = _custom_components(encoder, regressor, loss, feature_extractor, sampling, trainer_class)
    for name in ("encoder", "regressor"):
        if name in custom and not isinstance(custom[name], torch.nn.Module):
            raise TypeError("Custom {} must be a torch.nn.Module".format(name))
    if loss is not None and not callable(loss):
        raise TypeError("Custom loss must be callable")
    if sampling is not None and not callable(sampling):
        raise TypeError("Custom sampling must map SensorPartitions to LoaderPartitions")
    if feature_extractor is not None:
        geometry = ("output_shape", "output_length", "output_channels")
        if not isinstance(feature_extractor, torch.nn.Module) or any(
                not callable(getattr(feature_extractor, name, None)) for name in geometry):
            raise TypeError("A custom feature_extractor must be an nn.Module with output_shape, "
                            "output_length and output_channels methods")
    if trainer_class is not None and (not isinstance(trainer_class, type) or
                                      not issubclass(trainer_class, BaseTrainer)):
        raise TypeError("Custom trainer_class must inherit BaseTrainer")

    config = load_config(preset, dataset, overrides)
    extractor = feature_extractor
    bearing_data = bool(dataset and dataset.startswith(("FEMTO", "XJU")))
    if extractor is None and (config["feature_extraction_enabled"] or bearing_data):
        extractor = FeatureExtractor(**config["feature_extractor"])
    profile = config["training"]
    if profile["builder"] == "gaussian_rul":
        seed = config["bayesrul"]["seed"] if seed is None else seed
        if "ensemble" in config:
            explicit = read_overrides(overrides).get("ensemble", {})
            if "seed" not in explicit:
                config["ensemble"]["seed"] = seed
    if profile["sampling"] == "graph" and seed is not None:
        config["graph_seed"] = seed
    if partitions is None:
        from benchmarks.datasets.loading import load_partitions

        if profile["builder"] == "gaussian_rul" and dataset.startswith("NCMAPSS"):
            from benchmarks.datasets.readers.ncmapss_benchmark import load_benchmark_partitions

            options = ncmapss_benchmark_config()
            suffix = dataset[len("NCMAPSS"):].lstrip("-")
            if suffix:
                options["subsets"] = [int(suffix)]
            partitions = load_benchmark_partitions(dataset=dataset, **options)
        else:
            partitions = load_partitions(dataset, seed if seed is not None else 0,
                                         graph_windows=profile["sampling"] == "graph",
                                         test_history=profile.get("prediction") == "similarity")
    if dataset and dataset.startswith("FEMTO") and profile.get("graph_contract") == "STFA":
        from benchmarks.datasets.femto import FEMTO_SENSOR_ADJACENCY

        if config["sensor_adjacency"] is None:
            config["sensor_adjacency"] = FEMTO_SENSOR_ADJACENCY
    trainer = make_trainer(preset, config, partitions, device, extractor, seed, dataset,
                           sampling=sampling, encoder=encoder, regressor=regressor,
                           loss=loss, trainer_class=trainer_class)
    trainer.experiment_settings = dict(method=preset, dataset=dataset, overrides=config, seed=seed,
                                       custom=tuple(custom), supplied_partitions=supplied_partitions)
    return trainer


def _custom_components(encoder, regressor, loss, feature_extractor, sampling, trainer_class):
    return {name: value for name, value in (
        ("encoder", encoder), ("regressor", regressor), ("loss", loss),
        ("feature_extractor", feature_extractor), ("sampling", sampling),
        ("trainer_class", trainer_class),
    ) if value is not None}


def load_model(path, *, device=None, partitions=None, encoder=None, regressor=None, loss=None,
               feature_extractor=None, sampling=None, trainer_class=None) -> BaseTrainer:
    checkpoint = torch.load(str(path), map_location="cpu")
    settings = checkpoint.get("experiment")
    if not settings:
        raise ValueError("This checkpoint requires an existing trainer. Use its load_checkpoint method.")
    custom = _custom_components(encoder, regressor, loss, feature_extractor, sampling, trainer_class)
    if set(settings["custom"]) != set(custom):
        raise ValueError("Supply the original custom components: {}".format(", ".join(settings["custom"])))
    if settings["supplied_partitions"] and partitions is None:
        raise ValueError("Supply the original SensorPartitions to restore this experiment")
    trainer = experiment(settings["method"], settings["dataset"], overrides=settings["overrides"],
                         seed=settings["seed"], device=device, partitions=partitions, **custom)
    return trainer._restore_checkpoint(checkpoint)

"""Preset and dataset adapters for historical benchmark scripts."""
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np
import torch

from rulforge.components._registry import AUXILIARIES, DECODERS, ENCODERS, REGRESSORS
from rulforge.components.generic.projectors.pipeline import _NAMED_PROJECTORS
from benchmarks.datasets.configuration import load_config, ncmapss_benchmark_config, normalize_dataset, resolve_method
from rulforge import methods
from rulforge.configs import BAYESRUL_METHODS, PRESET_NAMES, read_overrides
from rulforge.data import FeatureExtractor, SensorPartitions
from rulforge.methods._experiment import BaseTrainer
from rulforge.methods._prediction import gaussian_forecast, label_scale
from rulforge.core.device import select_device

from rulforge.methods._assembly import make_trainer as _make_trainer
from rulforge.methods.direct_regression import DirectRegression, FlipoutRegression
from rulforge.methods.direct_regression.deterministic.direct_regression import _ARCHITECTURES
from rulforge.methods.representation_learning import AE


def benchmark_recipe(name, config):
    """Select the concrete method for a historical benchmark identifier."""
    if name == "modular" and (config or {}).get("training", {}).get("protocol") == "window_reconstruction":
        recipe = AE(device="cpu")
    elif name == "modular":
        recipe = DirectRegression(device="cpu")
    elif name in _ARCHITECTURES:
        recipe = DirectRegression(architecture=name, device="cpu")
    elif name == "cnn_autoencoder":
        recipe = AE(preset="cnn_autoencoder", device="cpu")
    elif name == "bayesian_lstm":
        recipe = FlipoutRegression(encoder="lstm", device="cpu")
    else:
        constructor = next((cls for cls in (getattr(methods, public) for public in methods.__all__)
                            if getattr(cls, "_preset", None) == name), None)
        if constructor is None:
            raise ValueError("Unknown benchmark preset {!r}".format(name))
        recipe = constructor(device="cpu")
    return recipe


def make_trainer(name, config, data, *args, trainer_class=None, **kwargs):
    """Attach benchmark settings to the model's normal training preparation."""
    if name == "temporal_loss":
        from tools._temporal import initialize_temporal_model, stochastic_temporal_plan, temporal_sampling

        if kwargs.get("sampling") is None:
            kwargs["sampling"] = temporal_sampling(config)
        return _make_trainer(name, config, data, *args, initialize_network=initialize_temporal_model,
                             stages=stochastic_temporal_plan, trainer_class=trainer_class,
                             forecast=lambda run, loader, validation: prediction_inputs(
                                 name, loader, run.model, run.loaders.train, run.loaders.scale, run.device, validation),
                             **kwargs)
    recipe = benchmark_recipe(name, config)
    return _make_trainer(name, config, data, *args, initialize_network=recipe._initialize_network,
                         stages=recipe._stages, trainer_class=trainer_class or recipe._trainer_class,
                         forecast=recipe._forecast_split, **kwargs)


def predict_batches(method, model, loader, scale, device, official_targets=None):
    forecast = (gaussian_forecast if method == "temporal_loss"
                else benchmark_recipe(method, getattr(model, "rul_config", None))._forecast)
    result = forecast(model, loader, scale, device)
    if official_targets is not None:
        targets = result["y_true"]
        if targets.shape != official_targets.shape or not np.allclose(targets, official_targets, atol=1e-4):
            raise ValueError("Evaluation samples do not match the official terminal RULs")
        result["y_true"] = official_targets
    return result


def prediction_inputs(method, loader, model, train, scale, device, validation=False):
    if method == "temporal_loss":
        if isinstance(loader, (tuple, list)) and len(loader) == 2:
            loader = loader[0]
        return gaussian_forecast(model, loader, label_scale(scale), device)
    recipe = benchmark_recipe(method, getattr(model, "rul_config", None))
    context = SimpleNamespace(model=model, device=device, loaders=SimpleNamespace(train=train, scale=scale))
    return recipe._forecast_split(context, loader, validation)

def available_methods(*, include_hidden=False) -> Tuple[str, ...]:
    return PRESET_NAMES + ("temporal_loss",) if include_hidden else PRESET_NAMES


def available_architectures(role: Optional[str] = None):
    catalogs = dict(encoder=ENCODERS, regressor=REGRESSORS, decoder=DECODERS,
                    projector=_NAMED_PROJECTORS,
                    auxiliary=AUXILIARIES, model=PRESET_NAMES)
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
    if dataset in ("FD001", "FD002", "FD003", "FD004"):
        trainer.dataset_info = {"name": dataset, "protocol": "nasa"}
    elif dataset and dataset.startswith("FEMTO"):
        trainer.dataset_info = {"name": dataset, "protocol": "phm2012"}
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

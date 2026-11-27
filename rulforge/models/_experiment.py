"""Construct preset experiments and restore their checkpoints."""
from typing import Optional, Tuple

import torch

from rulforge.architectures.registry import AUXILIARIES, DECODERS, ENCODERS, REGRESSORS
from rulforge.configs import BAYESRUL_METHODS, load_config, normalize_dataset, read_overrides
from rulforge.configs._model_names import HISTORICAL_METHODS, PUBLIC_METHODS, resolve_method
from rulforge.data import FeatureExtractor, SensorPartitions
from rulforge.trainers import BaseTrainer
from rulforge.trainers._state import select_device

from ._assembly import make_trainer
from ._networks import GRAPH_MODELS, MODELS


def available_methods(*, include_hidden=False) -> Tuple[str, ...]:
    """List the original preset identifiers used by experiment tools.

    Parameters
    ----------
    include_hidden : bool, optional
        Include explicit legacy-only presets. Use available_models for
        canonical family identifiers.

    Returns
    -------
    tuple of str
        Case-sensitive preset identifiers in alphabetical order.
    """
    return HISTORICAL_METHODS if include_hidden else PUBLIC_METHODS


def available_architectures(role: Optional[str] = None):
    """List the registered architectures by role.

    Parameters
    ----------
    role : str or None
        Catalog to query. Use None to return all catalogs. Default is ``None``.

    Returns
    -------
    tuple of str or dict
        Names for one role, or a mapping of roles to name tuples.

    Raises
    ------
    ValueError
        The specified role is absent from the architecture registry.
    """
    catalogs = dict(encoder=ENCODERS, regressor=REGRESSORS, decoder=DECODERS,
                    auxiliary=AUXILIARIES, model={**MODELS, **GRAPH_MODELS})
    if role is None:
        return {name: tuple(sorted(catalog)) for name, catalog in catalogs.items()}
    if role not in catalogs:
        raise ValueError("Unknown architecture role {!r}. Choose from {}".format(role, ", ".join(catalogs)))
    return tuple(sorted(catalogs[role]))


def experiment(method: str = "lstm", dataset: Optional[str] = None, *, overrides=None,
               seed: Optional[int] = 0, device=None, partitions: Optional[SensorPartitions] = None,
               encoder=None, regressor=None, loss=None, feature_extractor=None,
               sampling=None, trainer_class=None, variant=None) -> BaseTrainer:
    """Assemble an RUL experiment from a method and dataset preset.

    Parameters
    ----------
    method : str
        Public family, historical preset identifier or ``"modular"``.
        Default is ``"lstm"``.
    dataset : str or None
        Dataset identifier. None uses the partition identifier when supplied,
        or FD001 when the experiment loads its own data. Default is ``None``.
    overrides : mapping or path-like or None
        Configuration overrides as a mapping or a path to a JSON object.
        Default is ``None``.
    seed : int or None
        Experiment random seed. None leaves trainer RNG state unchanged and
        uses seed zero if loading dataset partitions. Default is ``0``.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU. Default is ``None``.
    partitions : SensorPartitions or None
        Pre-windowed trajectory splits. For a named dataset, any embedded
        dataset identifier must agree. Default is ``None``.
    encoder : torch.nn.Module or None
        Custom encoder. Its output_size and output_kind must match the preset
        readout. Default is ``None``.
    regressor : torch.nn.Module or None
        Custom readout matching the encoder shape and the preset prediction
        contract. Default is ``None``.
    loss : callable or None
        Custom objective with the same input and reduction contract as the
        preset objective. Default is ``None``.
    feature_extractor : torch.nn.Module or None
        Custom window extractor exposing output_shape, output_length and
        output_channels. None uses the preset or dataset extractor. Default is
        ``None``.
    sampling : callable or None
        Maps sensor partitions to method-compatible loader partitions. Default
        is ``None``.
    trainer_class : type or None
        Optional subclass of :class:`rulforge.trainers.BaseTrainer`. Default is
        ``None``.
    variant : str or None, optional
        Variant of the selected public model family. A ``"family:variant"``
        selector is also accepted in method.

    Returns
    -------
    rulforge.trainers.BaseTrainer
        Configured trainer ready for fitting and evaluation.

    Raises
    ------
    TypeError
        A supplied custom component or partition has an unsupported type.
    ValueError
        A preset is invalid, the dataset conflicts with the partitions, or
        an explicitly requested CUDA device is unavailable.

    Notes
    -----
    The standard data format is an ordered collection of floating sensor
    windows with shape (time, channels). Preset sampling creates paired, graph
    or padded sequence batches as needed. Bearing datasets enable feature
    extraction automatically. Use
    :meth:`rulforge.trainers.BaseTrainer.predict` for point or probabilistic
    forecasts in dataset units.

    For advanced customization, supply compatible registered architecture and
    loss selections under overrides, or inject components that satisfy the
    preset's contracts. Inspect the effective settings with
    :func:`rulforge.load_config`.

    Examples
    --------
    With the FD001 dataset installed, fit a default model and collect its
    test predictions.

    .. code-block:: python

        from rulforge import experiment

        run = experiment("lstm", "FD001", device="cpu")
        run.fit()
        forecasts = run.predict()

    See Also
    --------
    rulforge.load_config, rulforge.available_methods, rulforge.load_model
    """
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
        from rulforge.data.loading import load_partitions

        if profile["builder"] == "gaussian_rul" and dataset.startswith("NCMAPSS"):
            from rulforge.data.readers.ncmapss_benchmark import load_benchmark_partitions

            options = dict(config["ncmapss_benchmark"])
            suffix = dataset[len("NCMAPSS"):].lstrip("-")
            if suffix:
                options["subsets"] = [int(suffix)]
            partitions = load_benchmark_partitions(dataset=dataset, **options)
        else:
            partitions = load_partitions(dataset, seed if seed is not None else 0,
                                         graph_windows=profile["sampling"] == "graph",
                                         test_history=profile.get("prediction") == "similarity")
    if dataset and dataset.startswith("FEMTO") and profile.get("graph_contract") == "STFA":
        from rulforge.data.femto import FEMTO_SENSOR_ADJACENCY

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
    """Restore a saved preset experiment from a trusted checkpoint.

    Parameters
    ----------
    path : str or path-like
        File written by BaseTrainer.save_checkpoint.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU. Default is ``None``.
    partitions : rulforge.data.SensorPartitions or None
        Original pre-windowed splits, required if supplied when the experiment
        was created. Default is ``None``.
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component. Default is ``None``.
    regressor : torch.nn.Module or None
        Optional readout with the input and prediction contract of this
        architecture. Default is ``None``.
    loss : callable or None
        Objective applied to the supplied tensors. Default is ``None``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    sampling : callable or None
        Maps sensor partitions to method-compatible loader partitions. Default
        is ``None``.
    trainer_class : type or None
        Optional subclass of :class:`rulforge.trainers.BaseTrainer`. Default is
        ``None``.

    Returns
    -------
    rulforge.trainers.BaseTrainer
        Restored trainer with its weights, trainability and stage history.

    Raises
    ------
    ValueError
        The checkpoint lacks preset settings or required original inputs.

    Notes
    -----
    Recreate the experiment with its saved configuration. Supply the original
    partitions and custom components again if the experiment used them.
    Optimizers are created during subsequent fitting.
    """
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

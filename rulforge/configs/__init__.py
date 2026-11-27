"""Load and validate RUL model configurations."""
from collections.abc import Mapping
from copy import deepcopy
import json
import math
from pathlib import Path

from ._model_names import FAMILIES, resolve_method

ROOT = Path(__file__).resolve().parent
BAYESRUL_METHODS = tuple(FAMILIES["bayesrul"].variants.values())



def _read(path):
    with path.open() as stream:
        return json.load(stream)


def apply_overrides(defaults, overrides, location=""):
    """Merge and validate against the keys and types in the supplied defaults.

    Parameters
    ----------
    defaults : mapping or None
        Default options merged before explicit overrides.
    overrides : mapping or path-like or None
        Configuration overrides as a mapping or a path to a JSON object.
    location : str
        Prefix used to identify nested keys in validation errors. Default is
        ``''``.

    Returns
    -------
    dict
        Deep-copied defaults with validated overrides applied.
    """
    if not isinstance(overrides, Mapping):
        raise TypeError("Expected configuration object at {}".format(location or "root"))
    result = deepcopy(defaults)
    for key, value in overrides.items():
        if not isinstance(key, str):
            raise TypeError("Configuration keys must be strings")
        path = location + key
        if key not in defaults:
            raise ValueError("Unknown configuration key: " + path)
        result[key] = _validate(defaults[key], value, path)
    return result


def _validate(default, value, path):
    if path == "evaluation.metrics":
        from rulforge.evaluation.evaluator import REGISTRY

        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or any(
                not isinstance(metric, str) or metric not in REGISTRY for metric in value):
            raise ValueError("Invalid evaluation.metrics. Available metrics: " + ", ".join(REGISTRY))
        return list(value)
    if path == "evaluation.parameters":
        from rulforge.evaluation.evaluator import DEFAULT_PARAMETERS

        return apply_overrides(DEFAULT_PARAMETERS, value, path + ".") if value else {}
    if path.startswith("architectures.") and path.count(".") == 1:
        from rulforge.architectures.registry import selection_name

        if not isinstance(value, Mapping):
            return selection_name(value)
        previous = dict(default) if isinstance(default, Mapping) else {"name": default}
        selection = dict(value)
        selection.setdefault("name", previous["name"])
        name = selection_name(selection)
        if name == previous["name"]:
            selection["hyperparameters"] = dict(previous.get("hyperparameters", {}),
                                                **selection.get("hyperparameters", {}))
        return selection
    if path.startswith("losses.") and path.count(".") == 1:
        from rulforge.losses import loss_selection, stage_group

        if isinstance(value, Mapping) and "name" not in value:
            value = dict(value, name=default["name"])
        selection = loss_selection(value)
        if stage_group(default["name"]) != stage_group(selection["name"]):
            raise ValueError("Incompatible loss at " + path)
        if selection["name"] == default["name"]:
            options = dict(default.get("hyperparameters", {}))
            options.update(selection.get("hyperparameters", {}))
            if options:
                selection["hyperparameters"] = options
        return selection
    if isinstance(default, dict):
        return apply_overrides(default, value, path + ".")
    if isinstance(default, list):
        if not isinstance(value, (list, tuple)) or (default and not value):
            raise TypeError("Expected a nonempty sequence for " + path)
        if path.endswith((".band", ".betas", "ewc_clip", "comb", ".moving_window", ".stride",
                          ".pool_nodes", ".dense_dims", ".decoder_dims")) and len(value) != len(default):
            raise ValueError("Incorrect number of entries for " + path)
        if not default:
            if value:
                raise ValueError("Expected an empty configuration sequence for " + path)
            return []
        return [_validate(default[0], item, path + "[]") for item in value]
    if default is None:
        if value is None:
            return None
        if path.endswith("sensor_adjacency"):
            return _validate([[0.]], value, path)
        default = 0. if path == "max_grad_norm" else 0  # optional dimensions or gradient clipping
    if type(default) is float:
        valid = type(value) in (int, float) and math.isfinite(value)
    else:
        valid = type(default) is type(value)
    if not valid:
        raise TypeError("{} expects a finite number".format(path) if type(default) is float else
                        "{} expects {}, received {}".format(path, type(default).__name__, type(value).__name__))
    if path in {"epochs", "pretrain_epochs", "finetune_epochs", "teacher_epochs", "batch_size",
                "graph_batch_size", "evaluation_batch_size", "graph_training.num_epochs"} and value < 1:
        raise ValueError(path + " must be at least 1")
    return value


def normalize_dataset(dataset):
    """Normalize a dataset name to its configuration identifier.

    Parameters
    ----------
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.

    Returns
    -------
    str or None
        Uppercase dataset identifier with the CMAPSS- prefix removed for FD
        subsets.
    """
    if dataset is None:
        return None
    if not isinstance(dataset, str):
        raise TypeError("Dataset must be a name")
    name = dataset.upper()
    return name.split("-", 1)[1] if name.startswith("CMAPSS-FD") else name


def read_overrides(overrides):
    """Read user overrides from a mapping or JSON file.

    Parameters
    ----------
    overrides : mapping or path-like or None
        Configuration overrides as a mapping or a path to a JSON object.

    Returns
    -------
    mapping
        User options, or an empty mapping when omitted.
    """
    if isinstance(overrides, (str, Path)):
        overrides = _read(Path(overrides))
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise TypeError("Overrides must be a mapping or a path to a JSON object")
    return overrides


def load_config(model_name, dataset=None, overrides=None, *, variant=None):
    """Resolve a method configuration for an optional dataset.

    Parameters
    ----------
    model_name : str
        Method name used for dispatch or report metadata, as applicable.
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``. Default is
        ``None``.
    overrides : mapping or path-like or None
        Configuration overrides as a mapping or a path to a JSON object.
        Default is ``None``.
    variant : str or None, optional
        Variant of a public family. This can also be written as
        ``"family:variant"`` in model_name.

    Returns
    -------
    dict
        Resolved experiment settings independent of the source JSON files.

    Raises
    ------
    TypeError
        An override or preset identifier has an unsupported type.
    ValueError
        The preset, selection or override is invalid or incompatible.

    Notes
    -----
    Later values take precedence over earlier values in this order: shared defaults, method preset, dataset shared options, dataset method options, user overrides. The preset fixes its builder, sampling and prediction contracts. For graph methods, a flat epochs override maps to graph_training.num_epochs and batch_size is a fallback override for graph_batch_size. Inspect the returned mapping for effective method and dataset defaults.

    Common overrides include batch_size (default 32 in shared settings),
    evaluation_batch_size (64), learning rates (positive floats), epoch and
    batch counts (positive integers), and feature_extraction_enabled (False
    in shared settings, automatically enabled for bearing datasets). The
    architectures mapping accepts a registry name or a specification with
    name and hyperparameters. The losses mapping selects compatible
    objectives and their options by stage. Trainer schedules, preprocessing
    and inference draw counts are preset-specific. Evaluation parameters
    follow :meth:`rulforge.evaluation.evaluator.Evaluator.evaluate`.

    The JSON preset is the source of default values for method-level settings.
    The architecture section supplies method geometry while architectures
    selects registered components. The optimizer mapping supplies options
    such as Adam beta coefficients and epsilon. Staged presets can set
    pretrain_epochs, pretrain_lr, pretrain_patience, finetune_epochs and
    unfreeze_epoch. Draw counts under inference affect returned predictive
    samples. training_draws and validation_draws affect the corresponding
    sampled objectives. Sampling-specific options are passed through the
    preprocessing mapping.

    See Also
    --------
    rulforge.experiment, rulforge.available_methods
    """
    name = resolve_method(model_name, variant)
    modular = name == "modular"
    preset = ROOT / "modular.json" if modular else ROOT / "models" / (name + ".json")
    if Path(name).name != name or not preset.is_file():
        raise ValueError("Unknown RUL method {!r}. See available_methods().".format(name))
    defaults = _read(ROOT / "defaults.json")
    method_config = _read(preset)
    overrides = read_overrides(overrides)
    if modular:
        from rulforge.models._modular import modular_defaults

        method_config = modular_defaults(method_config, overrides)
    if name in BAYESRUL_METHODS:
        common = _read(ROOT / "bayesrul.json")
        if "losses" in method_config:
            common["losses"].update(method_config.pop("losses"))
        if "ensemble" in method_config:
            common["ensemble"] = method_config.pop("ensemble")
        method_config = apply_overrides(common, method_config)
    method_config["training"] = dict(defaults["training"], **method_config["training"])
    defaults.update(method_config)
    dataset = normalize_dataset(dataset)
    if dataset is not None:
        dataset = {"FD00{}".format(i): "CMAPSS-FD00{}".format(i) for i in range(1, 5)}.get(dataset, dataset)
        if Path(dataset).name != dataset:
            raise ValueError("Dataset must be a configuration identifier")
        path = ROOT / "datasets" / (dataset + ".json")
        if path.is_file():
            preset = _read(path)
            defaults = apply_overrides(defaults, preset.get("shared", {}))
            defaults = apply_overrides(defaults, preset.get("models", {}).get(name, {}))
    if name == "MVCNN":
        architecture = overrides.get("architecture")
        if isinstance(architecture, Mapping) and "window" in architecture:
            # Older experiment checkpoints included this ignored upstream option.
            architecture = dict(architecture)
            del architecture["window"]
            overrides = dict(overrides, architecture=architecture)
    if defaults["training"]["sampling"] == "graph":
        overrides = dict(overrides)
        if "epochs" in overrides:
            stages = overrides.get("graph_training", {})
            if not isinstance(stages, Mapping):
                raise TypeError("Expected configuration object at graph_training")
            overrides["graph_training"] = dict(dict(num_epochs=overrides.pop("epochs")), **stages)
        if "batch_size" in overrides:
            overrides.setdefault("graph_batch_size", overrides["batch_size"])
    config = apply_overrides(defaults, overrides)
    profile = config["training"]
    for key in ("protocol", "builder", "trainer", "sampling", "prediction", "objective", "optimization",
                "graph_contract", "representation_loss", "auxiliary_losses", "validation_loader"):
        if profile.get(key) != defaults["training"].get(key):
            raise ValueError("training.{} is fixed by the {!r} preset".format(key, model_name))
    from rulforge.architectures.registry import validate_selections

    validate_selections(config["architectures"])
    for role in ("model", "teacher", "student", "pretrainer"):
        if role in config["architectures"]:
            from rulforge.architectures.registry import selection_name

            current = selection_name(config["architectures"][role])
            expected = selection_name(defaults["architectures"][role])
            if current != expected:
                raise ValueError("architectures.{} requires {!r} for preset {!r}, received {!r}".format(
                    role, expected, model_name, current))
    from rulforge.losses import validate_stages

    validate_stages(config)
    if modular:
        from rulforge.models._modular import validate_composition

        validate_composition(config)
    for key, value in config.items():
        if (key == "lr" or key.endswith("_lr")) and value <= 0:
            raise ValueError(key + " must be positive")
    if config["training"]["builder"] == "stochastic_temporal":
        pairing = config["temporal_objective"]
        if pairing["fair_latent"]:
            raise ValueError("Analytical temporal CRPS has no fair sample correction")
        if not 0 <= pairing["min_delta"] < pairing["max_delta"] or pairing["max_pairs"] < 1:
            raise ValueError("Temporal pairing requires 0 <= min_delta < max_delta and max_pairs >= 1")
    if config["training"]["builder"] == "ranking":
        pairing = config["ranking_pairs"]
        if pairing["size"] < 2 or pairing["count"] < 1:
            raise ValueError("Ranking pairs require size >= 2 and count >= 1")
    if profile["builder"] == "gaussian_rul":
        _validate_bayesrul(config, defaults["bayesrul"]["method"])
    return config


def _validate_bayesrul(config, method):
    settings = config["bayesrul"]
    posterior, inference = settings["posterior"], config["inference"]
    if settings["method"] != method:
        raise ValueError("Select a BayesRUL method through its preset name")
    if inference["draws"] < 1 or inference["predictive_samples"] < 0:
        raise ValueError("BayesRUL requires positive draws and a nonnegative predictive sample count")
    if inference["variance_convention"] not in ("population", "sample"):
        raise ValueError("Unknown variance convention")
    if posterior["pretrain_epochs"] < 0 or posterior["training_draws"] < 1:
        raise ValueError("Invalid variational pretraining epochs or training draws")
    if min(posterior["initial_scale"], posterior["prior_scale"], posterior["pretrain_lr"]) <= 0:
        raise ValueError("BayesRUL variational scales and pretraining learning rate must be positive")
    if posterior["pretrain_epochs"] and not posterior["initialize_from_weights"]:
        raise ValueError("Deterministic pretraining requires initialization from weights")
    if posterior["normalization"] not in ("input_elements", "per_observation"):
        raise ValueError("Unknown negative ELBO normalization")
    if posterior["radial_kl"] not in ("monte_carlo", "analytic") or settings["clip_kind"] not in ("value", "norm"):
        raise ValueError("Invalid radial KL estimator or gradient clipping mode")
    if config["max_grad_norm"] is not None and config["max_grad_norm"] <= 0:
        raise ValueError("Gradient clipping threshold must be positive")
    if "ensemble" in config and (config["ensemble"]["size"] < 1 or
                                 not 0 <= config["ensemble"]["seed"] < 2 ** 32):
        raise ValueError("Deep ensembles require a positive size and a 32-bit seed")
    if not 0 <= settings["seed"] < 2 ** 32:
        raise ValueError("BayesRUL seed must be a 32-bit unsigned integer")


def bayesrul_reference_config():
    """Return documented BayesRUL defaults and Optuna search spaces."""
    return _read(ROOT / "bayesrul_reference.json")


def feature_config(overrides=None):
    """Resolve feature-extractor settings from shared defaults and overrides.

    Parameters
    ----------
    overrides : mapping or path-like or None
        Configuration overrides as a mapping or a path to a JSON object.
        Default is ``None``.

    Returns
    -------
    dict
        Resolved extractor settings.
    """
    defaults = _read(ROOT / "defaults.json")["feature_extractor"]
    return apply_overrides(defaults, {} if overrides is None else overrides, "feature_extractor.")


def graph_direct_config(method, dataset, dataset_id, batch_size, lr, patience):
    """Resolve the historical direct graph trainer options.

    Parameters
    ----------
    method : str
        Case-sensitive method preset name from
        :func:`rulforge.available_methods`.
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.
    dataset_id : str
        Sub-dataset identifier used by the historical graph configuration.
    batch_size : int
        Positive number of examples per batch.
    lr : float or str
        Learning rate or configuration key that supplies it.
    patience : int or None
        Number of validation epochs used by the early-stopping policy.
    """
    normal = dataset in ("BaseDataset", "PHM2012", "XJTU_SY")
    if not normal and dataset not in ("CMAPSS", "NCMAPSS"):
        raise ValueError("Unknown graph preset: " + dataset)
    preset = None if normal else "CMAPSS-" + dataset_id if dataset == "CMAPSS" else "NCMAPSS"
    direct = _read(ROOT / "graph_direct.json")
    overrides = {"early_stopping": direct["early_stopping"] if patience is None else patience}
    if normal:
        overrides["graph_batch_size"] = direct["batch_size"] if batch_size is None else batch_size
        overrides["lr"] = direct["lr"] if lr is None else lr
    return load_config(method, preset, overrides)


def dataset_reader_config(dataset):
    """Retrieve the reader settings for a configured dataset.

    Parameters
    ----------
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.

    Returns
    -------
    dict
        Reader name, options and dataset loading settings.
    """
    settings = _read(ROOT / "dataset_readers.json")
    if dataset not in settings:
        raise ValueError("Unsupported dataset {!r}. Choose from {}".format(dataset, ", ".join(settings)))
    return settings[dataset]


def experiment_config():
    """Read the shared dataset and experiment settings.

    Returns
    -------
    dict
        Shared experiment settings.
    """
    return _read(ROOT / "experiment.json")


def gan_preset(architecture, dataset, hidden_sizes):
    """Resolve the original SRGAN and LSTM preset names.

    Parameters
    ----------
    architecture : str
        Case-insensitive SRGAN architecture preset.
    dataset : str or None
        Dataset identifier, such as ``'FD001'`` or ``'FEMTO1'``.
    hidden_sizes : sequence of int or None
        Widths of successive hidden layers.

    Returns
    -------
    tuple
        Hidden layer widths and the preset's generator flag.
    """
    presets = _read(ROOT / "gan_presets.json")
    architecture = architecture.upper()
    if architecture not in presets["variants"]:
        raise ValueError("Unknown architecture: {}".format(architecture))
    variant = presets["variants"][architecture]
    if hidden_sizes is None:
        dataset = dataset.lower()
        if dataset == "cmapss":
            hidden_sizes = presets["cmapss_hidden_sizes"]
        elif dataset in ("pumps", "bearings"):
            hidden_sizes = variant["bearing_hidden_sizes"]
        else:
            raise ValueError("dataset must be cmapss, pumps or bearings")
    return hidden_sizes, variant["use_generator"]

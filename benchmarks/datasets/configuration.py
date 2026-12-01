"""Load dataset-specific options for reproducing the benchmark protocols."""
from pathlib import Path

from rulforge.configs import load_config as _model_config, preset_path, read_overrides
from rulforge.configs.model_configuration import ModelConfiguration, _read


ROOT = Path(__file__).resolve().parent / "presets"


_PRESET_ALIASES = {
    "contrastive_enhanced": {"default": "contrastive-enhanced"},
    "contrastive_loss": {"default": "contrastive-loss"},
    "gcu-transformer": {"default": "transformer"},
    "lstm-attention": {"default": "attention"},
    "stacked-lstm-mlp": {"default": "lstm"},
    "cnn-regression": {"default": "vae"},
    "rvae": {
        "joint-reconstruction": "rvae",
    },
    "cvae": {
        "feature-gru-frozen": "cvae",
    },
    "bayesrul": {
        "heteroscedastic": "bayesrul_hnn",
        "mc-dropout": "bayesrul_mcd",
        "deep-ensemble": "bayesrul_de",
        "local-reparameterization": "bayesrul_lrt",
        "flipout": "bayesrul_fo",
        "radial": "bayesrul_rad",
    },
}

def resolve_method(name, variant=None):
    """Resolve the preset identifiers used by the benchmark command line."""
    if not isinstance(name, str) or (variant is not None and not isinstance(variant, str)):
        raise TypeError("Method and variant must be names")
    if ":" in name:
        if variant is not None:
            raise ValueError("Give the benchmark variant once")
        name, variant = name.split(":", 1)
    if name in _PRESET_ALIASES:
        choices = _PRESET_ALIASES[name]
        variant = next(iter(choices)) if variant is None else variant
        if variant not in choices:
            raise ValueError("Unknown variant {!r} for {!r}. Choose from {}".format(
                variant, name, ", ".join(choices)))
        return choices[variant]
    if variant is not None:
        raise ValueError("Unknown benchmark family {!r}".format(name))
    if name != "temporal_loss":
        preset_path(name)
    return name


def _merge(base, updates):
    result = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = _merge(result[key], value)
        result[key] = value
    return result


def load_config(method, dataset=None, overrides=None, *, variant=None):
    """Apply the settings of a benchmark dataset to a model preset."""
    name = resolve_method(method, variant)
    dataset = normalize_dataset(dataset)
    options = {}
    if dataset is not None:
        dataset = "CMAPSS-" + dataset if dataset in ("FD001", "FD002", "FD003", "FD004") else dataset
        if Path(dataset).name != dataset:
            raise ValueError("Dataset must be a configuration identifier")
        path = ROOT / "datasets" / (dataset + ".json")
        if path.is_file():
            selected = _read(path)
            options = _merge(selected.get("shared", {}), selected.get("models", {}).get(name, {}))
    supplied = read_overrides(overrides)
    if "epochs" in supplied and "graph_training" in options:
        options["graph_training"].pop("num_epochs", None)
    if "batch_size" in supplied:
        options.pop("graph_batch_size", None)
    merged = _merge(options, supplied)
    if name == "temporal_loss":
        config = ModelConfiguration._load_preset(ROOT / "temporal_loss.json", merged)
        pairing = config["temporal_objective"]
        if pairing["fair_latent"]:
            raise ValueError("Analytical temporal CRPS has no fair sample correction")
        if not 0 <= pairing["min_delta"] < pairing["max_delta"] or pairing["max_pairs"] < 1:
            raise ValueError("Temporal pairing requires 0 <= min_delta < max_delta and max_pairs >= 1")
        return config
    return _model_config(name, overrides=merged)


def ncmapss_benchmark_config():
    return _read(ROOT / "ncmapss_benchmark.json")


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

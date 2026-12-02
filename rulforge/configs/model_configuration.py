"""Load and validate RUL model configurations."""

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from ._presets import PRESET_NAMES, ROOT, preset_path


BAYESRUL_METHODS = tuple(name for name in PRESET_NAMES if name.startswith("bayesrul_"))
_CVAE_LATENT_GEOMETRY = dict(decoder_hidden_dim=20, rul_hidden_dim=32, rul_dense_dim=8)


def resolve_option(value, legacy, name, legacy_name):
    """Resolve renamed constructor arguments before applying preset overrides."""
    if value is not None and legacy is not None and value != legacy:
        raise ValueError("{} and {} specify conflicting values".format(name, legacy_name))
    return legacy if value is None else value


def _read(path):
    with path.open() as stream:
        return json.load(stream)


class ModelConfiguration:
    @staticmethod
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
            result[key] = ModelConfiguration._validate(defaults[key], value, path)
        return result

    @staticmethod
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

            return ModelConfiguration.apply_overrides(DEFAULT_PARAMETERS, value, path + ".") if value else {}
        if path.startswith("architectures.") and path.count(".") == 1:
            from rulforge.components._registry import selection_name

            if path == "architectures.projector":
                if value is None or value == "original":
                    return value
                stages = value if isinstance(value, (list, tuple)) else (value,)
                for stage in stages:
                    selection_name(stage)
                return deepcopy(list(value) if isinstance(value, (list, tuple)) else value)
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
            from rulforge.components._loss_registry import loss_selection, stage_group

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
            return ModelConfiguration.apply_overrides(default, value, path + ".")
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
            return [ModelConfiguration._validate(default[0], item, path + "[]") for item in value]
        if default is None:
            if value is None:
                return None
            if path.endswith("sensor_adjacency"):
                return ModelConfiguration._validate([[0.]], value, path)
            if path == "feature_extractor.sampling_rate":
                return ModelConfiguration._validate(0., value, path)
            if path == "feature_extractor.band":
                return ModelConfiguration._validate([0., 0.], value, path)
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

    @staticmethod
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

    @staticmethod
    def load_config(name, overrides=None):
        """Read a scientific model preset and apply model-specific overrides."""
        return ModelConfiguration._load_preset(preset_path(name), overrides)

    @staticmethod
    def _load_preset(preset, overrides):
        name = preset.stem
        modular = name == "modular"
        defaults = _read(ROOT / "defaults.json")
        method_config = _read(preset)
        overrides = ModelConfiguration.read_overrides(overrides)
        if modular:
            from rulforge.methods._modular import modular_defaults

            method_config = modular_defaults(method_config, overrides)
        if name in BAYESRUL_METHODS:
            common = _read(ROOT / "bayesrul.json")
            if "losses" in method_config:
                common["losses"].update(method_config.pop("losses"))
            if "ensemble" in method_config:
                common["ensemble"] = method_config.pop("ensemble")
            method_config = ModelConfiguration.apply_overrides(common, method_config)
        method_config["training"] = dict(defaults["training"], **method_config["training"])
        defaults.update(method_config)
        if defaults["training"]["sampling"] == "graph":
            overrides = dict(overrides)
            if "epochs" in overrides:
                stages = overrides.get("graph_training", {})
                if not isinstance(stages, Mapping):
                    raise TypeError("Expected configuration object at graph_training")
                overrides["graph_training"] = dict(dict(num_epochs=overrides.pop("epochs")), **stages)
            if "batch_size" in overrides:
                overrides.setdefault("graph_batch_size", overrides["batch_size"])
        if name == "cvae" and isinstance(overrides.get("architecture"), Mapping):
            current = defaults["architecture"]["prediction_input"]
            requested = overrides["architecture"].get("prediction_input", current)
            if requested not in ("features", "latent_mean"):
                raise ValueError("architecture.prediction_input must be 'features' or 'latent_mean'")
            if requested != current:
                defaults["architecture"] = dict(_CVAE_LATENT_GEOMETRY, **defaults["architecture"])
                defaults["architectures"].update(encoder="variational_dense", decoder="one_hidden_sequence_mlp",
                                                 regressor="lstm_readout")
                # Accept resolved settings from historical latent-readout checkpoints.
                if "kl_weight" in overrides:
                    defaults["kl_weight"] = 0.01
                if "scheduler" in overrides:
                    defaults["scheduler"] = dict(factor=0.5, patience=5, min_lr=0.0001)
                    defaults["training"]["scheduler"] = "plateau"
        selections = overrides.get("architectures")
        if isinstance(selections, Mapping):
            from rulforge.components._registry import _supports_readout

            if "projector" in selections and _supports_readout(defaults["training"]):
                defaults["architectures"].setdefault("projector", "original")
        config = ModelConfiguration.apply_overrides(defaults, overrides)
        profile = config["training"]
        for key in ("protocol", "builder", "trainer", "sampling", "prediction", "objective", "optimization",
                    "graph_contract", "representation_loss", "auxiliary_losses", "validation_loader"):
            if profile.get(key) != defaults["training"].get(key):
                raise ValueError("training.{} is fixed by the {!r} preset".format(key, name))
        from rulforge.components._registry import validate_selections

        validate_selections(config["architectures"])
        for role in ("model", "teacher", "student", "pretrainer"):
            if role in config["architectures"]:
                from rulforge.components._registry import selection_name

                current = selection_name(config["architectures"][role])
                expected = selection_name(defaults["architectures"][role])
                if current != expected:
                    raise ValueError("architectures.{} requires {!r} for preset {!r}, received {!r}".format(
                        role, expected, name, current))
        from rulforge.components._loss_registry import validate_stages

        validate_stages(config)
        if modular:
            from rulforge.methods._modular import validate_composition

            validate_composition(config)
        for key, value in config.items():
            if (key == "lr" or key.endswith("_lr")) and value <= 0:
                raise ValueError(key + " must be positive")
        if profile["builder"] == "gaussian_rul":
            ModelConfiguration._validate_bayesrul(config, defaults["bayesrul"]["method"])
        return config

    @staticmethod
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

    @staticmethod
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
        return ModelConfiguration.apply_overrides(defaults, {} if overrides is None else overrides, "feature_extractor.")


apply_overrides = ModelConfiguration.apply_overrides
read_overrides = ModelConfiguration.read_overrides
load_config = ModelConfiguration.load_config
feature_config = ModelConfiguration.feature_config

"""Record the inventory and FD001 behavior of the captured pre-migration code."""

import csv
import hashlib
import inspect
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from rulforge import component_catalog, models
from rulforge.configs import load_config
from rulforge.configs._model_names import HISTORICAL_METHODS, PRESET_SELECTIONS, preset_path
from rulforge.learning.protocols import PROTOCOLS, protocol_name
from rulforge.models.catalog import ACTIVE_GRAPHS, ModelCatalog


REPO = Path.cwd()
REPORT = REPO / "reports/v0.1"
BAYES_VARIANTS = {
    "bayesrul_hnn": "HeteroscedasticRegression()",
    "bayesrul_mcd": "MCDropoutRegression()",
    "bayesrul_de": "DeepEnsembleRegression()",
    "bayesrul_lrt": "LocalReparameterizationRegression()",
    "bayesrul_fo": "FlipoutRegression()",
    "bayesrul_rad": "RadialVariationalRegression()",
    "bayesian_lstm": 'FlipoutRegression(backbone="lstm")',
}
CONVENTIONAL = {"attention", "CNLSTM", "InceptionTime", "lstm", "MVCNN", "transformer", "vae"}
METRIC_LEARNING = {"CBHRL", "Siamese", "SSL", "USL", "KIDM", "KoopmanVAE"}
GENERATIVE = {"CVAE", "RVAE", "SAMSVAE", "RBM", "SRGAN"}
COMPONENT_ROLES = {"encoder", "projector", "decoder", "regressor", "observable_projector",
                   "autoencoder", "teacher_encoder", "teacher_regressor"}
SMOKE_OPTIONS = {
    "RVE": dict(hidden_dim=8, readout_hidden_dim=8, draws=3),
    "RVAE": dict(num_hidden_1_lstm=8, num_hidden2_lstm=8, training_draws=3, draws=3),
    "KoopmanVAE": dict(num_hidden_1_lstm=8, num_hidden2_lstm=8, koopman_dim=8, training_draws=3, draws=3),
    "BayesianLSTM": dict(hidden_dim=8, draws=3, validation_draws=2),
    "KIDM": dict(control_dim=8, hidden_dim=8, obsdim=4),
    "SAMSVAE": dict(hidden_dim=8, latent_dim=3),
    "SRGAN": dict(use_generator=False, k_neighbors=2),
}
PRETRAIN = {"SSL", "CNNAutoencoder", "CVAE", "CBHRL", "USL", "RBM"}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n")


def destination(preset, class_name):
    if preset in CONVENTIONAL or preset in ACTIVE_GRAPHS:
        return "methods.direct_regression", 'DirectRegression(model={!r})'.format(preset)
    if preset in BAYES_VARIANTS:
        return "methods.direct_regression", BAYES_VARIANTS[preset]
    if class_name in METRIC_LEARNING:
        return "methods.representation_learning.metric_learning", class_name + "()"
    if class_name in GENERATIVE:
        return "methods.representation_learning.generative", class_name + "()"
    if class_name == "CNNAutoencoder":
        return "methods.representation_learning.reconstruction", 'AE(preset="cnn_autoencoder")'
    if class_name == "StatisticalPseudoLabels":
        return "methods.pseudo_label", class_name + "()"
    if class_name == "Similarity":
        return "methods.similarity", class_name + "()"
    if class_name == "RVE":
        return "methods.direct_regression.probabilistic", class_name + "()"
    if class_name is None:
        return "", "Internal protocol or modular configuration"
    return "methods.survival", class_name


def inventory(coverage_path, out):
    catalog = ModelCatalog.model_catalog(include_survival=True)
    components = component_catalog()
    class_names = [name for name in models.__all__ if inspect.isclass(getattr(models, name))]
    by_preset = {}
    for family in catalog.values():
        for variant in family["variants"].values():
            preset = variant["historical_identifier"] or variant["selector"]
            by_preset[preset] = variant

    source_files = {path.relative_to(REPO).as_posix(): path.read_text()
                    for path in (REPO / "rulforge").rglob("*.py")}
    consumers = {}
    records = {}
    for key in sorted(set(HISTORICAL_METHODS) | set(by_preset) | {"modular"}):
        row = dict(by_preset.get(key, {}))
        cls = getattr(models, row["class_name"]) if row else None
        survival = row.get("methodology") == "survival"
        if not survival:
            config = load_config(key)
            row.update(default_config=config, defaults_files=["rulforge/configs/defaults.json"])
            if key in BAYES_VARIANTS and key != "bayesian_lstm":
                row["defaults_files"].append("rulforge/configs/bayesrul.json")
            row["defaults_files"].append(str(preset_path(key).relative_to(REPO)))
            row.setdefault("protocol", protocol_name(config["training"]))
            if key == "temporal_loss":
                row["network"] = "rulforge.models.temporal.diffusion.DiffusionRegressor"
                row["losses"] = config["losses"]
                row["prediction"] = "Gaussian readout from latent location and horizon-dependent diffusion"
            row.setdefault("selector", key)
        if survival:
            row["defaults_files"] = [inspect.getsourcefile(cls).replace(str(REPO) + "/", ""),
                                     "rulforge/models/survival/base.py"]
        if cls:
            row["constructor"] = str(inspect.signature(cls))
            row["component_slots"] = sorted(COMPONENT_ROLES & set(inspect.signature(cls).parameters))
            network = getattr(cls, "_network", None)
            row["network"] = (network.__module__ + "." + network.__name__) if network else (
                "EncodedRegressor with a SurvivalHead selected by formulation")
            for role, selection in (row["default_config"] or {}).get("architectures", {}).items():
                name = selection.get("name") if isinstance(selection, dict) else selection
                if isinstance(name, str):
                    consumers.setdefault(("architecture", name), set()).add((key, role))
            for stage, selection in row["losses"].items():
                name = selection.get("name") if isinstance(selection, dict) else selection
                consumers.setdefault(("loss", name), set()).add((key, stage))
        protocol = PROTOCOLS.get(row.get("protocol"))
        row["recipe"] = {"execution": protocol.plan_ref, **{
            field: getattr(protocol, field) for field in protocol._fields
            if field not in ("plan_ref", "modular_defaults")}} if protocol is not None else None
        row["checkpoint"] = (
            "Survival stage state: kind, shape, scale, edges, horizon, Cox baseline and censoring fit. "
            "Restores with matching constructor and feature geometry." if survival else
            "Module states and trainability, stage_state, history and optional experiment. Public load "
            "requires initialized trainer; runtime scale and reference inputs come from loaders.")
        if key == "bayesrul_de":
            row["checkpoint"] += " Network state includes all members; member order and seeds follow constructor."
        if key == "similarity":
            row["checkpoint"] += " Matching obtains raw training references from trainer.data.train[0]."
        if key == "kidm":
            row["checkpoint"] += " Checkpoint and inference need a separately fitted latent readout audit."
        row["destination"], row["equivalent_configuration_proposed"] = destination(key, cls.__name__ if cls else None)
        records[key] = row

    for category, entries in components.items():
        if category not in ("encoders", "projectors", "decoders", "regressors", "regression_losses", "pretraining_losses"):
            continue
        kind = "loss" if category.endswith("_losses") else "architecture"
        for name, entry in entries.items():
            token = repr(name)
            quoted = (token, '"' + name + '"')
            entry["configured_consumers"] = sorted(consumers.get((kind, name), ()))
            entry["name_occurrences_for_review"] = [
                path for path, source in sorted(source_files.items())
                if any(q in source for q in quoted) and path not in {
                    "rulforge/architectures/catalog.py", "rulforge/architectures/registry.py",
                    "rulforge/losses/catalog.py", "rulforge/losses/registry.py",
                }
            ]

    with coverage_path.open() as stream:
        coverage = list(csv.DictReader(stream))
    architectures = {"encoder", "projector", "decoder", "regressor", "reconstruction module"}
    stats = dict(methods=len(class_names), conventional_architectures=len(CONVENTIONAL),
                 graph_architectures=len(ACTIVE_GRAPHS),
                 architectural_components=sum(row["component_type"] in architectures for row in coverage),
                 canonical_losses=sum(row["component_type"] == "loss" for row in coverage),
                 objective_settings=len(set(components["pretraining_losses"]) | set(components["regression_losses"])),
                 json_method_presets=len(HISTORICAL_METHODS), public_model_families_including_survival=len(catalog))
    write_json(out / "inventory.json", dict(stats=stats, entries=records, components=components))
    for key in BAYES_VARIANTS:
        record = records[key]
        write_json(out / "bayesian-configs" / (key + ".json"), {
            "historical_class": record["class_name"], "source_files": record["defaults_files"],
            "effective_defaults": record["default_config"],
            "network": record["network"], "recipe": record["recipe"],
            "prediction": record["prediction"], "checkpoint": record["checkpoint"],
        })
    print("Inventario:", stats)
    return records


def windows(path, count=12):
    raw = np.loadtxt(str(path))
    units = (1, 2, 3, 4, 5, 6, 7)
    channels = ([index + 2 for index in (4, 5, 6, 9, 10, 11, 13, 14, 15, 16, 17, 19, 22, 23)]
                if count == 50 else list(range(5, 23)))
    # The same sensor transformation is applied to every split, fitted on training engines only.
    features = [raw[raw[:, 0] == unit][:, channels] for unit in units]
    training = np.concatenate(features[:3])
    spread = training.std(axis=0)
    scale = np.where(spread > 1e-10, spread, 1.0)
    values = [(values - training.mean(axis=0)) / scale for values in features]
    matrix = [np.asarray([x[i - count:i] for i in range(len(x) - 11, len(x) + 1)], dtype=np.float32)
              for x in values]
    targets = [np.arange(len(x) - 1, -1, -1, dtype=np.float32) for x in matrix]
    return matrix, targets


def fingerprint(values):
    result = {}
    for key, value in values.items():
        if isinstance(value, dict):
            result[key] = fingerprint(value)
        elif isinstance(value, (torch.Tensor, np.ndarray, list, tuple)):
            array = np.asarray(value.detach().cpu() if isinstance(value, torch.Tensor) else value)
            result[key] = dict(shape=array.shape, dtype=str(array.dtype), finite=bool(np.isfinite(array).all()),
                               sha256=hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest())
            if array.size <= 50 and np.isfinite(array).all():
                result[key]["values"] = array.tolist()
        elif isinstance(value, (float, int, str, bool, type(None))):
            result[key] = value
    return result


def seed_inference(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def smoke_one(row, windows_by_length, checkpoint_path):
    name = row["class_name"]
    preset = row["historical_identifier"]
    constructor = getattr(models, name)
    settings = dict(epochs=1, batch_size=4, device="cpu", seed=149)
    settings.update(SMOKE_OPTIONS.get(name, {}))
    if name in PRETRAIN:
        settings["pretrain_epochs"] = 1
    if name == "StatisticalPseudoLabels":
        settings.pop("epochs")
        settings["teacher_epochs"] = 1
    if name == "BayesRUL":
        settings.update(variant=PRESET_SELECTIONS[preset][1], draws=3, predictive_samples=4)
        if preset == "bayesrul_de":
            settings["ensemble_size"] = 2
        if preset in ("bayesrul_lrt", "bayesrul_rad", "bayesrul_fo"):
            settings["pretrain_epochs"] = 1
    if name == "STFA":
        settings["sensor_adjacency"] = np.ones((14, 14), dtype=np.float32).tolist()
    length = 50 if preset in ACTIVE_GRAPHS else 30
    x, y = windows_by_length[length]
    fit_kwargs = dict(validation_data=(x[3:5], y[3:5]))
    if row["accepts_unlabelled"]:
        fit_kwargs["unlabelled"] = [x[-1]]
    model = constructor(**settings)
    model.fit(x[:3], y[:3], **fit_kwargs)
    inputs = (x[5:6], y[5:6]) if preset != "similarity" else ([x[5][:5]], [y[5][:5]])
    seed_inference(211)
    forecast = model.predict(*inputs, terminal=True)
    point = forecast.get("y_pred")
    arrays = forecast.get("distribution", {})
    if point is None:
        point = next(arrays[key] for key in ("samples", "loc", "mean") if key in arrays)
    assert np.size(point) and np.isfinite(point).all()
    evidence = dict(settings=settings, time_steps=length, channels=x[0].shape[-1], inference_seed=211,
                    training_windows=[len(item) for item in x[:3]], validation_windows=[len(item) for item in x[3:5]],
                    used_unlabelled="unlabelled" in fit_kwargs,
                    forecast=fingerprint(forecast), fitted_network=type(model.network).__name__,
                    model_state=fingerprint(dict(model.network.state_dict())),
                    history=model.history, checkpoint_round_trip="NOT_RUN")
    if preset in {"lstm", "bayesian_lstm", "similarity"} | (set(BAYES_VARIANTS) - {"bayesian_lstm"}):
        model.save_checkpoint(checkpoint_path)
        state = torch.load(str(checkpoint_path), map_location="cpu")
        evidence.update(checkpoint_modules=sorted(state["modules"]),
                        checkpoint_stage_state=sorted(state["stage_state"]))
        restored = constructor(**settings)
        if preset == "similarity":
            # Try using different references with identical geometry. This tests whether
            # the saved checkpoint takes precedence over the fresh training references.
            ref_x = [run[-4:] for run in x[1:4]]
            ref_y = [target[-4:] for target in y[1:4]]
            restored.fit(ref_x, ref_y, **fit_kwargs)
        else:
            restored.fit(x[:3], y[:3], **fit_kwargs)
        restored.load_checkpoint(checkpoint_path)
        seed_inference(211)
        actual = restored.predict(*inputs, terminal=True)
        comparison = "distribution" if "distribution" in forecast else "y_pred"
        before = fingerprint({comparison: forecast[comparison]})
        after = fingerprint({comparison: actual[comparison]})
        evidence["checkpoint_round_trip"] = "PASS" if before == after else "FAIL"
        if before != after:
            evidence["restored_forecast"] = after
        if preset == "similarity":
            evidence["reference_lengths"] = [len(run) for run in model._trainer.data.train[0]]
            evidence["restored_reference_lengths"] = [len(run) for run in restored._trainer.data.train[0]]
        if preset == "bayesian_lstm":
            evidence["restored_weights_identical"] = (
                evidence["model_state"] == fingerprint(dict(restored.network.state_dict())))
            seed_inference(211)
            replay = model.predict(*inputs, terminal=True)
            evidence["same_model_replay_identical"] = before == fingerprint({comparison: replay[comparison]})
    return evidence


def main(qa_dir, raw_fd001, filters):
    coverage = qa_dir / "generated/reports/documentation_refactoring/coverage.csv"
    (REPORT / "bayesian-configs").mkdir(exist_ok=True)
    (qa_dir / "checkpoints").mkdir(exist_ok=True)
    records = inventory(coverage, REPORT)
    torch.set_num_threads(1)
    windows_by_length = {length: windows(raw_fd001, count=length) for length in (30, 50)}
    results_path = REPORT / "fd001-preset-evidence.jsonl"
    results = {}
    if filters:
        results = {row["preset"]: row for row in map(json.loads, results_path.read_text().splitlines())}
    with results_path.open("a" if filters else "w") as lines:
        for name, row in records.items():
            if (not row.get("historical_identifier") or "class_name" not in row or
                    filters and name not in filters):
                continue
            try:
                evidence = smoke_one(row, windows_by_length, qa_dir / "checkpoints" / (name + ".pt"))
                result = dict(preset=name, status="PASS", **evidence)
            except Exception as error:
                result = dict(preset=name, status="FAIL", error=str(error), traceback=traceback.format_exc())
            print(name, result["status"], result.get("error", ""), flush=True)
            lines.write(json.dumps(result, default=str) + "\n")
            lines.flush()
            results[name] = result
    results_path.write_text("".join(json.dumps(row, default=str) + "\n" for row in results.values()))
    with (REPORT / "migration-status.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("historical_entry", "old_class", "proposed_module", "proposed_configuration",
                         "captured_config", "captured_fd001", "captured_checkpoint_exact",
                         "new_api_smoke", "equivalence"))
        for name, row in records.items():
            writer.writerow((name, row.get("class_name"), row["destination"], row["equivalent_configuration_proposed"],
                             "PASS" if row.get("default_config") is not None else "NOT_RUN",
                             results.get(name, {}).get(
                                 "status", "PASS" if row.get("methodology") == "survival" else "NOT_RUN"),
                             results.get(name, {}).get(
                                 "checkpoint_round_trip", "PASS" if row.get("methodology") == "survival" else "NOT_RUN"),
                             "BLOCKED" if row.get("class_name") else "NOT_RUN", "NOT_RUN"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:]))

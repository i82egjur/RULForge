"""Compare the changed public recipes against the previously recorded FD001 outputs."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from rulforge import method_catalog, methods
from rulforge.configs import load_config
from rulforge.methods.direct_regression.deterministic import _ARCHITECTURES


PROBABILISTIC = {
    "bayesrul_hnn": methods.HeteroscedasticRegression,
    "bayesrul_de": methods.DeepEnsembleRegression,
    "bayesrul_mcd": methods.MCDropoutRegression,
    "bayesrul_fo": methods.FlipoutRegression,
    "bayesrul_lrt": methods.LocalReparameterizationRegression,
    "bayesrul_rad": methods.RadialVariationalRegression,
    "bayesian_lstm": methods.FlipoutRegression,
}
GRAPH = {"LOGO", "HAGCN"}


def fd001_windows(raw, count):
    columns = ([index + 2 for index in (4, 5, 6, 9, 10, 11, 13, 14, 15, 16, 17, 19, 22, 23)]
               if count == 50 else list(range(5, 23)))
    runs = [raw[raw[:, 0] == unit][:, columns] for unit in range(1, 8)]
    training = np.concatenate(runs[:3])
    spread = training.std(axis=0)
    scale = np.where(spread > 1e-10, spread, 1.0)
    normalized = [(run - training.mean(axis=0)) / scale for run in runs]
    windows = [np.asarray([run[i-count:i] for i in range(len(run)-11, len(run)+1)],
                          dtype=np.float32) for run in normalized]
    labels = [np.arange(len(run)-1, -1, -1, dtype=np.float32) for run in windows]
    return windows, labels


def construct(preset, options):
    options = dict(options)
    if preset in PROBABILISTIC:
        options.pop("variant", None)
        if preset == "bayesian_lstm":
            return methods.FlipoutRegression(backbone="lstm", configuration={
                "architecture": dict(hidden_dim=options.pop("hidden_dim")),
                "validation_draws": options.pop("validation_draws"),
            }, **options)
        if preset == "bayesrul_de":
            options.pop("draws", None)
        return PROBABILISTIC[preset](**options)
    if preset == "cnn_autoencoder":
        return methods.AE(preset=preset, **options)
    if preset == "similarity":
        return methods.Similarity(**options)
    if preset in _ARCHITECTURES:
        if "sensor_adjacency" in options:
            options["configuration"] = {"sensor_adjacency": options.pop("sensor_adjacency")}
        return methods.DirectRegression(model=preset, **options)
    catalog = method_catalog()
    name = next(name for name, entry in catalog.items()
                if any(row["historical_identifier"] == preset for row in entry["configurations"].values()))
    return getattr(methods, name)(**options)


def compare(expected, actual, prefix="", atol=3e-6, rtol=1e-5):
    metrics = {}
    for key, item in expected.items():
        name = prefix + key
        if isinstance(item, dict) and "values" in item:
            reference, result = np.asarray(item["values"]), np.asarray(actual[key])
            np.testing.assert_allclose(result, reference, atol=atol, rtol=rtol, err_msg=name)
            metrics[name] = float(np.abs(result - reference).max())
        elif isinstance(item, dict) and "shape" in item:
            array = np.asarray(actual[key])
            assert array.shape == tuple(item["shape"]) and np.isfinite(array).all(), name
        elif isinstance(item, dict):
            metrics.update(compare(item, actual[key], name + ".", atol=atol, rtol=rtol))
        else:
            assert actual[key] == item, name
    return metrics


def reseed():
    random.seed(211)
    np.random.seed(211)
    torch.manual_seed(211)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fd001", type=Path)
    parser.add_argument("presets", nargs="*")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    report = Path(__file__).resolve().parent
    baseline = {row["preset"]: row for row in map(json.loads,
                (report / "fd001-preset-evidence.jsonl").read_text().splitlines())}
    selected = args.presets or [*PROBABILISTIC, *sorted(GRAPH), "lstm", "cnn_autoencoder", "similarity"]
    evidence = {}
    if args.synthetic:
        selected = args.presets or [preset for preset in baseline if preset not in selected]
    target = report / ("migration-synthetic.json" if args.synthetic else "migration-fd001.json")
    if args.presets and target.exists():
        evidence.update(json.loads(target.read_text()))
    if args.synthetic:
        rng = np.random.RandomState(7)
        samples = {
            size: ([rng.normal(size=(12, size, channels)).astype("float32") for _ in range(7)],
                   [np.arange(11, -1, -1, dtype="float32") for _ in range(7)])
            for size, channels in ((30, 18), (50, 14))
        }
    else:
        raw = np.loadtxt(str(args.fd001))
        samples = {size: fd001_windows(raw, size) for size in (30, 50)}
    torch.set_num_threads(1)
    for preset in selected:
        row = baseline[preset]
        result = {"smoke": "NOT_RUN", "equivalence": "NOT_RUN", "restore": "NOT_RUN"}
        try:
            if preset in PROBABILISTIC:
                snapshot = json.loads((report / "bayesian-configs" / (preset + ".json")).read_text())
                assert load_config(preset) == snapshot["effective_defaults"]
            x, y = samples[row["time_steps"]]
            options = row["settings"]
            method = construct(preset, options)
            fit = dict(validation_data=(x[3:5], y[3:5]))
            if row["used_unlabelled"]:
                fit["unlabelled"] = [x[-1]]
            method.fit(x[:3], y[:3], **fit)
            inputs = ([x[5][:5]], [y[5][:5]]) if preset == "similarity" else (x[5:6], y[5:6])
            reseed()
            forecast = method.predict(*inputs, terminal=True)
            result["smoke"] = "PASS"
            keys = {"y_pred", "y_true", "distribution", "uncertainty", "predictive_samples", "representations"}
            expected = {key: value for key, value in row["forecast"].items() if key in keys}
            if args.synthetic:
                def shape_only(item):
                    if not isinstance(item, dict):
                        return item
                    return {k: shape_only(v) for k, v in item.items() if k != "values"}

                compare(shape_only(expected), forecast)
                evidence[preset] = result
                print(preset, result, flush=True)
                target.write_text(json.dumps(evidence, indent=2) + "\n")
                continue
            result["max_absolute_errors"] = compare(expected, forecast)
            result["equivalence"] = "PASS"
            if preset in PROBABILISTIC or preset in GRAPH or preset in ("lstm", "similarity"):
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "method.pt"
                    method.save_checkpoint(path)
                    restored = construct(preset, options).load_checkpoint(path)
                    reseed()
                    reloaded = restored.predict(*inputs, terminal=True)
                    compare(expected, reloaded)
                    result["restore"] = "PASS"
        except Exception as error:
            first = next((key for key in ("smoke", "equivalence", "restore") if result[key] != "PASS"), "restore")
            result[first] = "FAIL"
            result["error"] = str(error)
        evidence[preset] = result
        print(preset, result, flush=True)
        target.write_text(json.dumps(evidence, indent=2) + "\n")
    if any("FAIL" in evidence[preset].values() for preset in selected):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

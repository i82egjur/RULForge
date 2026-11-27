"""Run the BayesRUL data smoke matrix through the public RULForge API."""
import argparse
import csv
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import torch

from rulforge import experiment, load_model
from rulforge.data import FeatureExtractor, SensorPartitions, load_partitions
from rulforge.configs import feature_config
from rulforge.data.readers.ncmapss_benchmark import load_benchmark_partitions


METHODS = ("hnn", "mcd", "de", "lrt", "fo", "rad")
BACKBONES = ("linear", "conv", "conv2", "inception")
SEED = 12345


def _small_split(split, limit, trajectories=None):
    x, y = split
    pairs = []
    for windows, targets in zip(x[:trajectories], y[:trajectories]):
        if len(targets) == 1:
            pairs.append((windows[-1:], targets))
        else:
            indices = np.linspace(0, len(windows) - 1, min(len(windows), limit), dtype=int)
            pairs.append((windows[indices], targets[indices]))
    return tuple(map(list, zip(*pairs)))


def _partitions(dataset):
    if dataset == "NCMAPSS":
        return load_benchmark_partitions(subsets=(1,), max_windows_per_unit=8)
    data = load_partitions(dataset)
    return SensorPartitions(_small_split(data.train, 8, 4), _small_split(data.validation, 4, 4),
                            data.test, dataset, data.censored_proportion, data.validation_labels_known)


def _evaluation(run, forecast):
    report = run.evaluate(prediction=forecast)
    metrics = report["metrics"]
    for name, entry in dict(metrics["deterministic"], **metrics["probabilistic"]).items():
        if entry["status"] != "ok":
            raise ValueError("Unexpected {} metric status: {}".format(name, entry))
    exact = None
    if forecast["distribution"]["kind"] == "gaussian_mixture":
        exact = run.evaluate(prediction=forecast, metrics=["nll", "crps", "picp", "rmsce", "sharpness"],
                             evaluation_parameters=dict(gaussian_approximation=False, confidence=.95))
        if any(entry["status"] != "ok" for entry in exact["metrics"]["probabilistic"].values()):
            raise ValueError("Missing a Gaussian mixture score")
    return report, exact


def _checkpoint(run, data, reference, workspace):
    path = workspace / "checkpoint.pt"
    run.save_checkpoint(path)
    restored = load_model(path, partitions=data, device=run.device)
    torch.manual_seed(SEED)
    forecast = restored.predict()
    if restored.history != run.history:
        raise AssertionError("Checkpoint stage history differs")
    for key in reference["distribution"]:
        np.testing.assert_array_equal(reference["distribution"][key], forecast["distribution"][key])
    np.testing.assert_array_equal(reference["y_pred"], forecast["y_pred"])


def _expected_rejection(backbone, method, geometry):
    time, features = geometry
    if backbone == "conv" and (time < 11 or features < 18):
        return "BayesRUL Conv requires time >= 11 and sensors >= 18"
    if backbone == "conv2" and min(time, features) < (8 if method == "mcd" else 4):
        return "BayesRUL Conv2 requires time and sensors"
    if backbone == "inception" and features != 18:
        return "BayesRUL Inception benchmark requires exactly 18 input features"


def _run_case(dataset, data, backbone, method, geometry, device, workspace):
    adapted = backbone == "inception_adapted"
    name = "bayesrul_" + method
    encoder = dict(name="bayesrul_inception", hyperparameters=dict(require_18_sensors=False)) if adapted else "bayesrul_" + backbone
    options = dict(epochs=1, batch_size=8, evaluation_batch_size=25,
                   architectures=dict(encoder=encoder),
                   inference=dict(draws=3, predictive_samples=3))
    if method in ("lrt", "fo", "rad"):
        options["bayesrul"] = dict(posterior=dict(pretrain_epochs=1))
    if method == "de":
        options["ensemble"] = dict(size=2)
    row = dict(dataset=dataset, backbone=backbone, method=method, device=str(device),
               time_steps=geometry[0], features=geometry[1])
    rejection = _expected_rejection(backbone, method, geometry)
    try:
        run = experiment(name, dataset, partitions=data, overrides=options, seed=SEED, device=device)
    except ValueError as exc:
        if rejection and rejection in str(exc):
            return dict(row, status="INCOMPATIBLE", reason=str(exc))
        return dict(row, status="FAILED", reason=str(exc))
    if rejection:
        return dict(row, status="FAILED", reason="Incompatible geometry was accepted")
    try:
        run.fit()
        torch.manual_seed(SEED)
        forecast = run.predict()
        if not np.isfinite(forecast["uncertainty"]["total_variance"]).all():
            raise FloatingPointError("Nonfinite predictive variance")
        report, exact = _evaluation(run, forecast)
        _checkpoint(run, data, forecast, workspace)
    except (ValueError, RuntimeError, AssertionError, FloatingPointError) as exc:
        return dict(row, status="FAILED", reason="{}: {}".format(type(exc).__name__, exc))
    return dict(row, status="PASSED", reason="", history=run.history, report=report,
                exact_mixture_report=None if exact is None else exact["metrics"],
                train_windows=len(run.loaders.train.dataset), validation_windows=len(run.loaders.validation.dataset),
                test_windows=report["sample_count"])


def _regressions(dataset, data, device):
    results = []
    for method in ("bayesian_lstm", "InceptionTime"):
        options = dict(epochs=1, batch_size=8)
        if method == "bayesian_lstm":
            options.update(inference=dict(draws=3), validation_draws=3)
        run = experiment(method, dataset, partitions=data, overrides=options, seed=SEED, device=device)
        run.fit()
        metrics = ["rmse", "nll", "crps", "sharpness"] if method == "bayesian_lstm" else ["rmse"]
        report = run.evaluate(metrics=metrics)
        status = ("PASSED" if all(entry["status"] == "ok" for group in report["metrics"].values()
                                 for entry in group.values()) else "FAILED")
        results.append(dict(dataset=dataset, method=method, device=str(device), status=status,
                            history=run.history, report=report))
    return results


def _csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write(output, rows, regressions, datasets, device):
    output.mkdir(parents=True, exist_ok=True)
    identifiers = ["dataset", "backbone", "method", "device", "time_steps", "features", "status", "reason"]
    _csv(output / "bayesrul_compatibility.csv", rows, identifiers)
    validation = []
    for row in rows + regressions:
        report = row.get("report", {})
        metrics = report.get("metrics", {})
        prob = metrics.get("probabilistic", {})
        validation.append(dict(row, test_windows=report.get("sample_count", ""),
                               rmse=metrics.get("deterministic", {}).get("rmse", {}).get("value", ""),
                               nll=prob.get("nll", {}).get("value", ""), checkpoint="PASSED" if "history" in row
                               and "backbone" in row else ""))
    _csv(output / "bayesrul_validation.csv", validation, identifiers + [
        "train_windows", "validation_windows", "test_windows", "checkpoint", "rmse", "nll"])
    results = dict(python=platform.python_version(), pytorch=str(torch.__version__),
                   cuda_available=torch.cuda.is_available(), device=str(device), seed=SEED, datasets=datasets,
                   runs=rows, existing_method_regressions=regressions)
    with (output / "bayesrul_results.json").open("w") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    """Execute all compatible real-data combinations sequentially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(1)
    rows, regressions, datasets = [], [], {}
    with tempfile.TemporaryDirectory(prefix="rulforge-bayesrul-") as directory:
        for dataset in ("NCMAPSS", "FD001", "FEMTO1"):
            partitions = _partitions(dataset)
            raw = tuple(partitions.train[0][0].shape[1:])
            geometry = FeatureExtractor(**feature_config()).output_shape(*raw) if dataset == "FEMTO1" else raw
            datasets[dataset] = dict(raw_shape=raw, effective_shape=geometry,
                                     training=sum(map(len, partitions.train[1])),
                                     validation=sum(map(len, partitions.validation[1])),
                                     test=sum(map(len, partitions.test[1])),
                                     partition="DS01-005, at most eight windows per unit" if dataset == "NCMAPSS"
                                     else "RULForge reader with reduced train and validation windows")
            backbones = BACKBONES + (("inception_adapted",) if geometry[1] != 18 else ())
            for backbone in backbones:
                for method in METHODS:
                    result = _run_case(dataset, partitions, backbone, method, geometry, device, Path(directory))
                    rows.append(result)
                    print(dataset, backbone, method, result["status"], result.get("reason", ""), flush=True)
            if dataset != "NCMAPSS":
                regressions.extend(_regressions(dataset, partitions, device))
    _write(args.output_dir, rows, regressions, datasets, device)
    if any(row["status"] == "FAILED" for row in rows + regressions):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

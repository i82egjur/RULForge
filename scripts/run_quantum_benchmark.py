#!/usr/bin/env python
"""Parallel, resumable QDR-RUL benchmark using the RULForge experiment API."""
import argparse
import csv
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "quantum_rul"
DATASETS = ("FD001", "FD002", "FD003", "FD004", "XJU1", "XJU2", "XJU3")
SEEDS = (1, 2, 3, 4, 5)
METHODS = ("hnn", "mcd", "de", "lrt", "fo", "rad")
BACKBONES = ("inception", "linear", "conv2", "conv")
METRICS = ("rmse", "mae", "crps", "nll", "picp90", "mpiw90", "nmpiw90",
           "reliability90", "nasa_mean", "phm2012", "train_seconds", "inference_seconds",
           "peak_rss_mib")
NAN = float("nan")


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as stream:
        temporary = stream.name
    try:
        writer(temporary)
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, payload):
    def save(temporary):
        with open(temporary, "w") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
    atomic(path, save)


def write_csv(path, rows, columns):
    def save(temporary):
        with open(temporary, "w", newline="") as stream:
            writer = csv.DictWriter(stream, columns, extrasaction="ignore", restval=NAN)
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, save)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with open(path, "rb") as stream:
        hashed = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(block)
        return hashed.hexdigest()


def configurations(suite):
    if suite == "smoke":
        yield "XJU1", "bayesrul_hnn", "conv", {}
    for dataset in (("FD001",) if suite == "smoke" else DATASETS):
        if suite in ("smoke", "primary"):
            for method, backbone in itertools.product(METHODS, BACKBONES):
                yield dataset, "bayesrul_" + method, backbone, {}
            for method in ("hnn", "mcd"):
                yield dataset, "qdr_rul_" + method, "q4_b2", dict(bottleneck="quantum")
        if suite in ("smoke", "sweep"):
            for method, budget, kind in itertools.product(
                    ("hnn", "mcd"), (250, 1000, 5000) if suite == "sweep" else (250,),
                    ("quantum", "mlp", "matched_mlp", "fourier")):
                if suite == "smoke" and kind == "quantum":
                    continue
                yield dataset, kind + "_rul_" + method, "budget_" + str(budget), dict(
                    bottleneck=kind, budget=budget)
        if suite == "ablations":
            for method, (qubits, blocks, entangle, reupload) in itertools.product(
                    ("hnn", "mcd"), ((2, 2, True, True), (6, 2, True, True),
                                     (4, 1, True, True), (4, 4, True, True),
                                     (4, 2, False, True), (4, 2, True, False))):
                name = "q{}_b{}_e{}_r{}".format(qubits, blocks, int(entangle), int(reupload))
                yield dataset, "qdr_rul_" + method, name, dict(bottleneck="quantum",
                    qubits=qubits, blocks=blocks, entangle=entangle, reupload=reupload)


def run_record(dataset, model, config_id, selection, seed, suite):
    quantum = selection.get("bottleneck") == "quantum"
    tag = Path(dataset) / model / config_id / ("seed_" + str(seed))
    if suite != "primary":
        tag = Path(suite) / tag
    record = dict(dataset=dataset, model=model, config_id=config_id, selection=selection,
                  seed=seed, suite=suite, status="queued", attempts=0,
                  backend="torchquantum_statevector" if quantum else "pytorch",
                  device="cpu", runner_hash=file_hash(__file__))
    record["config_hash"] = digest(record)
    record.update({key: str(OUT / directory / tag.with_suffix(ext)) for key, directory, ext in (
        ("config_path", "configs", ".json"), ("log_path", "logs", ".log"),
        ("checkpoint_path", "checkpoints", ".pth"), ("prediction_path", "predictions", ".csv"),
        ("metrics_path", "metrics", ".json"))})
    return record


def load_data(dataset, seed, smoke):
    import numpy as np
    from benchmarks.datasets.configuration import dataset_reader_config
    from benchmarks.datasets.loading import get_sliding_split, load_partitions
    from rulforge.data.partitions import SensorPartitions
    from benchmarks.datasets.readers.cmapss import CmapssReader
    from benchmarks.datasets.readers.xjtu_sy import XjtuSyReader

    options = dataset_reader_config(dataset)["options"]
    if dataset.startswith("FD"):
        reader = CmapssReader(**options)
        split_ids = {}

        def split(units):
            train, valid = get_sliding_split(units, seed)
            if smoke:
                train, valid = train[:4], valid[:2]
            split_ids.update(train=[i + 1 for i in train], validation=[i + 1 for i in valid])
            return train, valid

        x, y, vx, vy, tx, ty, scaler = reader.load_train_only_scaled_splits(split, return_scaler=True)
        split_ids["test"] = list(range(1, len(tx) + 1))
        if smoke:
            x, y, vx, vy = ([v[:32] for v in arrays] for arrays in (x, y, vx, vy))
            tx, ty = vx, vy
            split_ids["test"] = split_ids["validation"]
        data = SensorPartitions((x, y), (vx, vy), (tx, ty), dataset=dataset)
        normalizer = {key: getattr(scaler, key).tolist() for key in ("scale_", "min_", "data_min_", "data_max_")}
    else:
        reader = XjtuSyReader(**options)
        preparator = reader._preparator
        scaler_path = Path(preparator._get_scaler_path())
        if not scaler_path.is_file():
            raise FileNotFoundError("Train-only XJTU scaler absent: " + str(scaler_path))
        split_ids = {out: list(preparator.run_split_dist[src]) for out, src in (
            ("train", "dev"), ("validation", "val"), ("test", "test"))}
        data = load_partitions(dataset, seed)
        scaler = preparator.load_scaler()
        normalizer = {key: np.asarray(getattr(scaler, key)).tolist() for key in ("mean_", "scale_", "var_")}
        normalizer["source_sha256"] = file_hash(scaler_path)
        if smoke:
            train = tuple([run[:16] for run in runs] for runs in data.train)
            valid = tuple([run[:16] for run in runs] for runs in data.validation)
            data = SensorPartitions(train, valid, valid, dataset=dataset)
            split_ids["test"] = split_ids["validation"]
    return data, split_ids, dict(reader=reader.hparams, normalizer=normalizer)


def distribution(loc, scale):
    if len(loc) == 1:
        return dict(kind="gaussian", mean=loc[0], std=scale[0])
    return dict(kind="gaussian_mixture", loc=loc, scale=scale)


def worker(record):
    import numpy as np
    import torch
    from tools._benchmark import experiment
    from rulforge.data import FeatureExtractor
    from benchmarks.datasets.configuration import load_config
    from rulforge.evaluation.metrics.deterministic import DeterministicMetrics as D
    from rulforge.evaluation.metrics.probabilistic import ProbabilisticMetrics as P, normal_absolute
    from rulforge.methods._experiment import BaseTrainer
    from rulforge.core.training.seed import seed_training

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)
    logging.info("Python %s, PyTorch %s, CPU, one Torch thread", sys.version.split()[0], torch.__version__)
    seed, dataset = record["seed"], record["dataset"]
    smoke = record["suite"] == "smoke"
    method = record["model"].rsplit("_", 1)[-1]
    preset = "bayesrul_" + method
    seed_training(seed)
    data, split_ids, preprocessing = load_data(dataset, seed, smoke)
    selection = dict(record["selection"])
    draws = 4 if smoke else 100
    overrides = dict(evaluation_batch_size=128, inference=dict(draws=draws, variance_convention="population"))
    if method == "de":
        overrides["ensemble"] = dict(seed=seed * 10000)
    if smoke:
        overrides.update(epochs=1, batch_size=32)
        if method == "de":
            overrides["ensemble"]["size"] = 2
        if method in ("lrt", "fo", "rad"):
            overrides["bayesrul"] = dict(posterior=dict(pretrain_epochs=1))
    if selection:
        budget = selection.pop("budget", None)
        qubits, blocks = selection.get("qubits", 4), selection.get("blocks", 2)
        if budget:
            shape = data.train[0][0].shape[-2:]
            if dataset.startswith("XJU"):
                shape = FeatureExtractor(**load_config(preset, dataset)["feature_extractor"]).output_shape(*shape)
            width_cost = 3 * shape[1] + 1 + 2 * qubits
            selection["width"] = max(1, round((budget - 3 * qubits - 2 - 2 * qubits * blocks) / width_cost))
            if selection["bottleneck"] == "matched_mlp":
                selection["hidden"] = max(1, round((2 * qubits * blocks - qubits) / (2 * qubits + 1)))
        selection["dropout"] = 0.241437 if method == "mcd" else 0.
        encoder = dict(name="qdr_temporal", hyperparameters=selection)
        overrides.update(preprocessing=dict(normalize_rul=True), epochs=1 if smoke else 100,
                         early_stopping=15, lr=.001, batch_size=32 if smoke else 128)
    else:
        backbone = record["config_id"]
        encoder = dict(name="bayesrul_" + backbone, hyperparameters=(
            dict(require_18_sensors=False) if backbone == "inception" else {}))
    overrides["architectures"] = dict(encoder=encoder)
    resolved = load_config(preset, dataset, overrides)
    provenance = dict(record=record, resolved=resolved, splits=split_ids, preprocessing=preprocessing,
                      python=sys.version, torch=torch.__version__, command=sys.argv,
                      worker_source_sha256=file_hash(__file__),
                      dataset_checksums=str(OUT / "environment" / "data-sha256.txt"))
    write_json(record["config_path"], provenance)

    class CRPSTrainer(BaseTrainer):
        def _stages(self):
            preparation, downstream = super()._stages()
            for stage in downstream:
                stage.validate = self.validation_crps
            return preparation, downstream

        def validation_crps(self, candidate):
            # Isolate Monte Carlo validation from shuffling and training draws.
            state = torch.get_rng_state()
            torch.manual_seed(seed + 50000)
            rng = np.random.RandomState(seed + 50000)
            total, count = 0., 0
            try:
                for windows, target in self.loaders.validation:
                    loc, scale = (v.squeeze(-1).cpu().numpy().astype(np.float64)
                                  for v in candidate.predict_conditionals(windows, draws=draws))
                    y = target.numpy().reshape(-1).astype(np.float64)
                    if len(loc) == 1:
                        forecast = distribution(loc, scale)
                    else:
                        index = rng.randint(len(loc), size=(draws, len(y)))
                        columns = np.arange(len(y))
                        samples = rng.normal(loc[index, columns], scale[index, columns])
                        forecast = dict(kind="samples", samples=samples)
                    total += len(y) * P.crps(y, forecast)
                    count += len(y)
            finally:
                torch.set_rng_state(state)
            return total / count

    trainer = experiment(preset, dataset, overrides=overrides, seed=seed,
                         partitions=data, device="cpu", trainer_class=CRPSTrainer)
    provenance["label_scale"] = float(trainer.loaders.scale)
    provenance["resolved"] = trainer.hyperparameters
    write_json(record["config_path"], provenance)
    members = getattr(trainer.model, "members", (trainer.model,))
    counts = [sum(p.numel() for p in member.parameters() if p.requires_grad) for member in members]
    start = time.monotonic()
    trainer.fit()
    train_seconds = time.monotonic() - start
    path = record["checkpoint_path"]
    best = {}
    for entry in trainer.history:
        stage = entry["stage"]
        value = entry["validation"]
        if value is not None and (stage not in best or value < best[stage]["validation"]):
            best[stage] = entry
    batches = trainer.loaders.validation if smoke else trainer.loaders.test
    windows = next(iter(batches))[0][:4]
    torch.manual_seed(seed + 60000)
    before = trainer.model.predict_conditionals(windows, draws=draws)
    def checkpoint(temporary):
        trainer.save_checkpoint(temporary)
        payload = torch.load(temporary, map_location="cpu")
        payload.update(benchmark=provenance, best_validation=best)
        torch.save(payload, temporary)
    atomic(path, checkpoint)
    trainer.load_checkpoint(path)
    torch.manual_seed(seed + 60000)
    after = trainer.model.predict_conditionals(windows, draws=draws)
    if any(not torch.equal(left, right) for left, right in zip(before, after)):
        raise ValueError("Checkpoint reload changed predictions")

    seed_training(seed + 70000)
    start = time.monotonic()
    pred = trainer.predict(validation=smoke)
    inference_seconds = time.monotonic() - start
    target, mean = pred["y_true"], pred["y_pred"]
    forecast = pred["distribution"]
    loc = forecast["loc"] if "loc" in forecast else forecast["mean"][None, :]
    scale = forecast["scale"] if "scale" in forecast else forecast["std"][None, :]
    observation_crps = normal_absolute(loc - target, scale).mean(axis=0)
    for mu, sigma in zip(loc, scale):
        observation_crps -= normal_absolute(mu - loc, np.hypot(sigma, scale)).mean(axis=0) / (2 * len(loc))
    interval = P.interval(forecast, .90)
    residual = mean - target
    metrics = dict(rmse=D.rmse(residual), mae=D.mae(residual), crps=float(observation_crps.mean()),
                   nll=P.nll(target, forecast), picp90=P.picp(target, interval),
                   mpiw90=P.mpiw(interval), nmpiw90=P.nmpiw(target, interval) if np.ptp(target) else NAN,
                   reliability90=P.reliability_score(target, interval, .90),
                   nasa_mean=D.nasa_score(residual) / len(target) if dataset.startswith("FD") else NAN,
                   phm2012=D.phm2012_score(residual, target) if dataset.startswith("XJU") and np.all(target > 0) else NAN,
                   train_seconds=train_seconds, inference_seconds=inference_seconds,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if not all(np.isfinite(values).all() for values in (target, mean, *interval)):
        raise FloatingPointError("Nonfinite predictions")
    required = set(METRICS) - {"nmpiw90", "nasa_mean", "phm2012"}
    if any(not math.isfinite(metrics[key]) for key in required) or any(math.isinf(v) for v in metrics.values()):
        raise FloatingPointError("Nonfinite metrics: " + str(metrics))
    assets = split_ids["validation" if smoke else "test"]
    labels = data.validation[1] if smoke else data.test[1]
    coordinates = [(asset, index) for asset, run in zip(assets, labels) for index in range(len(run))]
    if len(coordinates) != len(target):
        raise ValueError("Prediction rows do not align with dataset assets")
    uncertainty = pred["uncertainty"]
    rows = [dict(asset=asset, index=index, target=float(y), prediction=float(mu), lower90=float(lo),
                 upper90=float(hi), crps=float(crps), aleatoric_variance=float(ale), epistemic_variance=float(epi))
            for (asset, index), y, mu, lo, hi, crps, ale, epi in zip(coordinates, target, mean, *interval, observation_crps,
                uncertainty["aleatoric_variance"], uncertainty["epistemic_variance"])]
    write_csv(record["prediction_path"], rows, tuple(rows[0]))
    quantum = record["backend"] == "torchquantum_statevector"
    qubits, blocks = (selection.get("qubits", 4), selection.get("blocks", 2)) if quantum else (0, 0)
    gate_count = qubits * (2 * blocks + (blocks if selection.get("reupload", True) else 1)
                          + (blocks if selection.get("entangle", True) else 0))
    depth = 2 * blocks + (blocks if selection.get("reupload", True) else 1)
    depth += qubits * blocks if selection.get("entangle", True) else 0
    write_json(record["metrics_path"], dict(metrics, config_hash=record["config_hash"],
                parameters=sum(counts), component_parameters=counts[0], ensemble_size=len(counts),
                budget=record["selection"].get("budget", NAN), qubits=qubits, blocks=blocks,
                gate_count=gate_count, circuit_depth=depth if quantum else 0,
                python=sys.version.split()[0], torch=torch.__version__, inference_draws=len(loc),
                artifacts={key: file_hash(record[key]) for key in
                           ("config_path", "checkpoint_path", "prediction_path")}))


PARAMETERS = ("parameters", "component_parameters", "ensemble_size", "budget", "qubits",
              "blocks", "gate_count", "circuit_depth", "inference_draws")
IDENTIFIERS = ("suite", "dataset", "model", "config_id", "device", "backend")


def verified(record):
    try:
        result = json.loads(Path(record["metrics_path"]).read_text())
        expected = ("config_path", "checkpoint_path", "prediction_path")
        if (result["config_hash"] == record["config_hash"] and
                all(file_hash(record[key]) == result["artifacts"][key] for key in expected)):
            return result
    except (OSError, ValueError, KeyError):
        pass
    return None


def summarize(records):
    from statistics import mean, stdev

    groups = {}
    for row in records:
        key = tuple(row[column] for column in IDENTIFIERS)
        groups.setdefault(key, []).append(row)
    by_statistic = ([], [])
    for key, rows in groups.items():
        valid = [row for row in rows if row["status"] == "succeeded"]
        group = dict(zip(IDENTIFIERS, key), n_expected_seeds=len(rows),
                     n_completed_seeds=len(valid), complete=len(valid) == len(rows),
                     seeds=" ".join(str(row["seed"]) for row in valid))
        for name in PARAMETERS:
            group[name] = valid[0].get(name, NAN) if valid else NAN
        for dest, statistic, minimum in zip(by_statistic, (mean, stdev), (1, 2)):
            result = dict(group)
            for metric in METRICS:
                values = [row.get(metric, NAN) for row in valid]
                result[metric] = (statistic(values) if len(values) >= minimum and
                                  all(math.isfinite(v) for v in values) else NAN)
            dest.append(result)
    return by_statistic


def aggregate(manifest, validated):
    records = list(manifest.values())
    rows = []
    for record in records:
        if record["suite"] == "smoke":
            continue
        result = validated.get(record["metrics_path"]) if record["status"] == "succeeded" else None
        row = {**record, **(result or {})}
        if record["status"] == "succeeded" and result is None:
            row.update(status="failed", reason="Artifact integrity check failed")
        rows.append(row)
    results = OUT / "results"
    cols = IDENTIFIERS + ("seed", "status", "config_hash", "python", "torch") + PARAMETERS + METRICS
    write_csv(results / "results_raw.csv", rows, cols)
    means, stds = summarize(rows)
    group_cols = IDENTIFIERS + ("seeds", "n_expected_seeds", "n_completed_seeds", "complete") + PARAMETERS
    write_csv(results / "results_mean.csv", means, group_cols + METRICS)
    write_csv(results / "results_std.csv", stds, group_cols + METRICS)
    write_csv(results / "parameter_efficiency.csv", means, group_cols + METRICS)
    write_csv(results / "failed_runs.csv",
              [dict(r, retries=max(0, r["attempts"] - 1)) for r in records
               if r["status"] in ("failed", "blocked")],
              IDENTIFIERS + ("seed", "status", "attempts", "retries", "config_hash", "reason", "log_path"))
    counts = {status: sum(r["status"] == status and r["suite"] == suite for r in records)
              for suite in ("primary",) for status in ("queued", "running", "succeeded", "failed", "blocked")}
    smoke = {status: sum(r["status"] == status and r["suite"] == "smoke" for r in records)
             for status in counts}
    report = ["# QDR-RUL benchmark", "", "## Status", "",
              "| Suite | Queued | Running | Succeeded | Failed | Blocked |",
              "| --- | ---: | ---: | ---: | ---: | ---: |",
              "| Primary | " + " | ".join(map(str, counts.values())) + " |",
              "| Smoke | " + " | ".join(map(str, smoke.values())) + " |"]
    for suite in ("sweep", "ablations"):
        report.append("| " + suite.title() + " | " +
                      " | ".join(str(sum(r["status"] == s and r["suite"] == suite for r in records))
                                 for s in counts) + " |")
    complete = [row for row in means if row["complete"]]
    report += ["", "{} complete five-seed groups. See the CSVs for partial runs and exclusions.".format(len(complete)),
               "The [analysis index](figures/README.md) is refreshed at each phase boundary.",
               "", "Both backends use CPU. TorchQuantum uses noiseless exact state-vector expectations.",
               "HNN width is conditional aleatoric uncertainty. MCD additionally varies the conditional mean through dropout.",
               "No engineering equivalence margin was established. Effect sizes and intervals are exploratory.",
               "Model selection uses validation only. See [protocol.md](protocol.md) for the fixed analysis plan.", ""]
    atomic(OUT / "REPORT.md", lambda path: Path(path).write_text("\n".join(report)))


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--jobs", type=int, default=1, help="maximum concurrent training processes")
    parser.add_argument("--suite", choices=("smoke", "primary", "sweep", "ablations", "all"), default="all")
    parser.add_argument("--quantum-python")
    parser.add_argument("--classical-python", default=sys.executable)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker))
        return
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    conda = os.environ.get("CONDA_EXE")
    if not conda or not Path(conda).is_file():
        parser.error("CONDA_EXE must point to the Conda executable")
    results = OUT / "results"
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "runner.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = results / "manifest.json"
        manifest = json.loads(path.read_text()) if path.exists() else {}
        validated = {}
        suites = ("smoke", "primary", "sweep", "ablations")
        for suite in suites:
            for dataset, model, config_id, selection in configurations(suite):
                for seed in (1,) if suite == "smoke" else SEEDS:
                    row = run_record(dataset, model, config_id, selection, seed, suite)
                    key = "/".join(map(str, (suite, dataset, model, config_id, seed)))
                    old = manifest.get(key)
                    if old is None or (old["status"] in ("queued", "blocked") and old["attempts"] == 0):
                        manifest[key] = row
                    chosen = manifest[key]
                    result = verified(chosen) if chosen["attempts"] else None
                    if result:
                        validated[chosen["metrics_path"]] = result
                        chosen.update(status="succeeded", reason="")
                    elif chosen["status"] == "succeeded":
                        chosen.update(status="failed", reason="Completed artifact failed validation")
                    if chosen["status"] == "running":
                        row["attempts"] = chosen["attempts"]
                        row["interruptions"] = chosen.get("interruptions", []) + [
                            dict(log_path=chosen["log_path"], command=chosen.get("command"))]
                        row["status"] = "queued" if row["attempts"] < 2 else "failed"
                        row["reason"] = "Previous worker interrupted before verified artifacts"
                        chosen = manifest[key] = row
                    if chosen["config_id"] == "conv" and dataset.startswith("FD"):
                        chosen.update(status="blocked",
                                      reason="BayesRUL Conv requires >=18 features, C-MAPSS uses 14")

        def publish():
            write_json(path, manifest)
            aggregate(manifest, validated)

        publish()
        for suite in suites if args.suite == "all" else (args.suite,):
            if suite in ("sweep", "ablations"):
                prerequisites = ("primary",) if suite == "sweep" else ("primary", "sweep")
                if any(r["status"] in ("queued", "running") for r in manifest.values()
                       if r["suite"] in prerequisites):
                    print("Deferred " + suite + " until prerequisite runs finish", flush=True)
                    break
            rows = [row for row in manifest.values() if row["suite"] == suite]
            if suite == "primary":
                def priority(row):
                    first = {"qdr_rul_hnn": 0, "bayesrul_hnn": 1, "qdr_rul_mcd": 2}
                    return (DATASETS.index(row["dataset"]), first.get(row["model"], 3),
                            BACKBONES.index(row["config_id"]) if row["config_id"] in BACKBONES else 0,
                            row["model"], row["seed"])
                rows.sort(key=priority)
            active = {}
            def launch(row):
                result = validated.get(row["metrics_path"])
                if result is not None:
                    row.update(status="succeeded", reason="")
                    return
                if row["status"] == "succeeded":
                    row.update(status="failed", reason="Previously completed artifact failed validation")
                if row["attempts"] >= 2 or (row["status"] == "failed" and not args.retry_failed):
                    return
                if row["config_id"] == "conv" and row["dataset"].startswith("FD"):
                    row.update(status="blocked", reason="BayesRUL Conv requires >=18 features, C-MAPSS uses 14")
                    return
                quantum = row["backend"] == "torchquantum_statevector"
                interpreter = (args.quantum_python if quantum or
                               (suite == "sweep" and args.quantum_python) else args.classical_python)
                if not interpreter or not Path(interpreter).is_file():
                    row.update(status="blocked", reason="Validated Conda interpreter unavailable")
                    return
                row.update(status="running", reason="", attempts=row["attempts"] + 1)
                prefix = Path(interpreter).parent.parent
                payload = {key: value for key, value in row.items() if key not in ("command", "interruptions")}
                row["command"] = [conda, "run", "--no-capture-output", "--prefix", str(prefix),
                                  "python", "-u", __file__, "--worker", json.dumps(payload)]
                # The lock remains inherited by the worker if the controller dies.
                publish()
                print("Running", row["suite"], row["dataset"], row["model"], row["config_id"], row["seed"], flush=True)
                log = Path(row["log_path"])
                log.parent.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=str(row["seed"]),
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                with log.open("a") as stream:
                    proc = subprocess.Popen(row["command"], cwd=str(ROOT), stdout=stream, stderr=stream,
                                            env=env, pass_fds=(lock.fileno(),), start_new_session=True)
                active[proc] = row

            def finish(proc, row):
                log = Path(row["log_path"])
                result = verified(row) if proc.returncode == 0 else None
                if result:
                    validated[row["metrics_path"]] = result
                    row.update(status="succeeded")
                else:
                    error = log.read_text(errors="replace").splitlines()
                    details = error[-1] if error else "Empty worker log"
                    row.update(status="failed", reason="Exit {}. {}".format(proc.returncode, details))
                publish()

            pending = iter(rows)
            try:
                while True:
                    if len(active) < args.jobs:
                        row = next(pending, None)
                        if row is not None:
                            launch(row)
                            continue
                    if not active:
                        break
                    for proc, row in list(active.items()):
                        if proc.poll() is not None:
                            finish(proc, row)
                            del active[proc]
                    if active:
                        time.sleep(0.5)
            except KeyboardInterrupt:
                for proc in active:
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGINT)
                        except ProcessLookupError:
                            pass
                for proc, row in active.items():
                    if proc.wait() == 0:
                        finish(proc, row)
                    else:
                        row.update(status="queued" if row["attempts"] < 2 else "failed",
                                   reason="Worker interrupted before verified artifacts")
                publish()
                raise
            publish()
            analysis = ROOT / "scripts" / "analyze_quantum_benchmark.py"
            if analysis.exists():
                classical_prefix = Path(args.classical_python).parent.parent
                subprocess.run([conda, "run", "--no-capture-output", "--prefix", str(classical_prefix),
                                "python", str(analysis)], cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()

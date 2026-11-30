"""Record each completed benchmark against the current inventory and historical smoke runs."""
import csv
import fcntl
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
STATUS_FIELDS = (
    "model model_family canonical_version original_framework current_framework source_file "
    "fd001_status femto1_status mathematical_equivalence notes "
    "feature_extractor_compatible forward_pass backward_pass training_pass inference_pass "
    "full_training_completed failure_reason execution_time"
).split()
RESULT_FIELDS = (
    "model status phase dataset mode device seed stage_epochs batch_cap scaler configuration rmse "
    "nasa_score log_nasa_score phm2012_score crps picp_90 mpiw_90 nmpiw_90 gradient_steps "
    "updated_parameter_steps test_engines raw_input_shape feature_shape feature_calls "
    "probe_forward_backward train_seconds eval_seconds wall_seconds peak_cpu_mib peak_gpu_mib "
    "reason evidence prior_evidence"
).split()
METRICS = ("rmse", "nasa_score", "log_nasa_score", "phm2012_score", "crps", "picp_90", "mpiw_90")
RESULT_FIELDS += [field for metric in METRICS for field in ("previous_" + metric, "delta_" + metric)]
OUTCOMES = {"in_progress": "IN_PROGRESS", "pass": "PASSED", "metric_overflow": "PASSED",
            "failed": "FAILED", "blocked": "BLOCKED"}
START = "<!-- Current benchmark start -->"
END = "<!-- Current benchmark end -->"


def read_csv(path):
    if path.is_file():
        with path.open(newline="") as stream:
            return {row["model"]: row for row in csv.DictReader(stream)}
    return {}


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[model] for model in sorted(rows))
    temporary.replace(path)


def update(model_names, record):
    with (REPORTS / "model_status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _update(model_names, record)


def compare_previous(record):
    """Compare only matching executed smoke workloads, allowing a renamed entry."""
    dataset = record["dataset"].lower()
    directory = REPORTS / (dataset + "_runs")
    old_model = {"cnn_autoencoder": "lightning_vae", "rve": "rvae_nahuel"}.get(record["model"], record["model"])
    for phase in ("code_cleanup_" + dataset, "code_cleanup_followup_" + dataset,
                  "code_cleanup_epoch_parity_" + dataset, "consolidation_final_" + dataset,
                  "consolidation_" + dataset):
        path = directory / phase / old_model / "result.json"
        if not path.is_file():
            continue
        previous = json.loads(path.read_text())
        keys = ("dataset", "mode", "device", "seed", "stage_epochs", "batch_cap", "scaler",
                "censored_fraction", "raw_input_shape", "configuration", "feature_shape",
                "hyperparameters")
        old_settings = {key: previous.get(key) for key in keys}
        actual_settings = {key: record.get(key) for key in keys}
        if record["model"] == "rve":
            # The historical signature exposed unused optimizer and schedule
            # arguments. Source inspection verifies the effective settings.
            old_settings.pop("hyperparameters")
            actual_settings.pop("hyperparameters")
        if record["model"] == "cnn_autoencoder":
            for settings in (old_settings, actual_settings):
                settings["hyperparameters"] = dict(settings["hyperparameters"] or {})
                settings["hyperparameters"].pop("method", None)
        if previous.get("status") not in ("pass", "metric_overflow") or old_settings != actual_settings:
            continue
        record["prior_evidence"] = str(path.relative_to(REPORTS.parent))
        for metric in METRICS:
            old, new = previous.get(metric), record.get(metric)
            if old is not None:
                record["previous_" + metric] = old
                if new is not None:
                    record["delta_" + metric] = new - old
        break


def update_progress(snapshots):
    path = REPORTS / "progress.md"
    previous = path.read_text()
    base, _, remainder = previous.partition(START)
    tail = remainder.partition(END)[2]
    lines = [START, "", "## Native PyTorch smoke validation", "",
             "| Model | FD001 | FEMTO1 |", "| --- | --- | --- |"]
    models = sorted(snapshots["fd001"].keys() | snapshots["femto1"].keys())
    for name in models:
        cells = []
        for dataset in ("fd001", "femto1"):
            row = snapshots[dataset].get(name, {})
            status = row.get("status", "PENDING")
            evidence = row.get("evidence")
            cells.append("[{}]({})".format(status, Path(evidence).relative_to("reports"))
                         if evidence else status)
        lines.append("| `{}` | {} | {} |".format(name, *cells))
    temporary = path.with_suffix(".tmp")
    temporary.write_text((base.rstrip() + "\n\n" + "\n".join(lines) + "\n\n" + END + tail).rstrip() + "\n")
    temporary.replace(path)


def _update(model_names, record):
    status_path = REPORTS / "model_status.csv"
    combined = read_csv(status_path)
    model = record["model"]
    if model not in model_names:
        return
    for name in model_names:
        combined.setdefault(name, {"model": name, "fd001_status": "PENDING", "femto1_status": "PENDING"})
    combined = {name: combined[name] for name in model_names}

    dataset = record["dataset"].lower()
    paths = {key: REPORTS / (key + "_results.csv") for key in ("fd001", "femto1")}
    snapshots = {key: read_csv(path) for key, path in paths.items()}
    results, status = snapshots[dataset], combined[model]
    current = dict(record, status=OUTCOMES[record["status"]])
    if current["status"] == "PASSED" and record.get("mode") == "smoke":
        compare_previous(current)
    if current["status"] == "PASSED" and record.get("mode") == "full":
        status["full_training_completed"] = "true"
    preserve_smoke = results.get(model, {}).get("status") == "PASSED" and record.get("mode") == "full"
    if not preserve_smoke:
        results[model] = current
        status[dataset + "_status"] = current["status"]

    for name, row in combined.items():
        evidence = [table.get(name, {}) for table in snapshots.values()]
        for field, key in (("forward_pass", "gradient_steps"), ("backward_pass", "gradient_steps"),
                           ("training_pass", "train_seconds"), ("inference_pass", "eval_seconds")):
            successful = any(entry.get("status") == "PASSED" or entry.get(key) not in (None, "", "0", 0)
                             for entry in evidence)
            row[field] = "true" if successful else ""
        femto = evidence[1]
        if femto.get("status") == "PASSED" or femto.get("probe_forward_backward") in (True, "True"):
            row["feature_extractor_compatible"] = "true"
        row["execution_time"] = " / ".join(
            "{} {:.3f}s".format(key.upper(), float(table[name]["wall_seconds"]))
            for key, table in snapshots.items() if table.get(name, {}).get("wall_seconds") not in (None, ""))
        row["failure_reason"] = " / ".join(
            "{} {}".format(key.upper(), table[name]["reason"])
            for key, table in snapshots.items() if table.get(name, {}).get("reason"))

    write_csv(paths[dataset], RESULT_FIELDS, results)
    extra_fields = sorted({key for row in combined.values() for key in row} - set(STATUS_FIELDS))
    write_csv(status_path, STATUS_FIELDS + extra_fields, combined)
    if current["status"] != "IN_PROGRESS":
        update_progress(snapshots)

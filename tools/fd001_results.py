"""Collect historical and current FD001 experiment records."""
import argparse
import csv
import json
from pathlib import Path


REPORTS = Path(__file__).resolve().parents[1] / "reports"
COLUMNS = (
    "phase mode model dataset device seed stage_epochs batch_cap scaler censored_fraction configuration entry "
    "status reason gradient_steps nonzero_gradient_steps test_engines rmse nasa_score log_nasa_score crps picp mpiw "
    "train_seconds eval_seconds wall_seconds peak_cpu_mib peak_gpu_mib picp_90 mpiw_90 nmpiw_90 min_predictive_std "
    "parameters trainable_parameters checked_optimizer_steps updated_parameter_steps sinkhorn_evaluations "
    "hyperparameters preprocessing checkpoint run_directory"
).split()


def collect(destination, phases=(), roots=None, replace=False):
    roots = roots or [REPORTS / "fd001_runs"]
    records = []
    for root in roots:
        for path in sorted(root.glob("*/*/result.json")):
            phase = path.parent.parent.name
            if phases and phase not in phases:
                continue
            try:
                record = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                record = dict(phase=phase, model=path.parent.name, dataset="FD001",
                              status="failed", reason="Result serialization failed; see run.log")
            if phase == "baseline" and record["model"] != "similarity":
                record.setdefault("scaler", "legacy_cache")
            if phase.startswith("full_"):
                record.setdefault("mode", "full")
                record.setdefault("scaler", "train_only")
                record.setdefault("stage_epochs", 0)
                record.setdefault("batch_cap", 0)
            for name in ("hyperparameters", "preprocessing"):
                if name in record:
                    record[name] = json.dumps(record[name], sort_keys=True)
            record["run_directory"] = str(path.parent.relative_to(root))
            records.append(record)
    if not records:
        raise ValueError("No matching FD001 result records")
    output = destination.with_suffix(destination.suffix + ".tmp") if replace else destination
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    if replace:
        output.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("phases", nargs="*")
    parser.add_argument("--runs", type=Path, action="append", help="Run roots to collect")
    parser.add_argument("--replace", action="store_true", help="Atomically replace the destination CSV")
    args = parser.parse_args()
    collect(args.destination, args.phases, args.runs, args.replace)

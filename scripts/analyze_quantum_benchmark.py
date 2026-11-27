"""Analyze validated five-seed groups from the sequential RUL benchmark."""
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

from run_quantum_benchmark import OUT, SEEDS, atomic, verified, write_csv


def key(row):
    return tuple(row[field] for field in ("suite", "dataset", "model", "config_id"))


def prediction_stats(left_path, right_path):
    def read(path):
        with open(path, newline="") as stream:
            return {(r["asset"], r["index"]): tuple(float(r[name]) for name in
                    ("target", "prediction", "crps")) for r in csv.DictReader(stream)}

    left, right = read(left_path), read(right_path)
    # Compact models restore float32-normalized targets to native units.
    if set(left) != set(right) or any(
            not math.isclose(left[k][0], right[k][0], rel_tol=1e-6, abs_tol=1e-5) for k in left):
        raise ValueError("Paired predictions must share asset IDs, indices and targets")
    stats = {}
    for coordinate, (target, location, score) in left.items():
        reference_target, reference, reference_score = right[coordinate]
        values = stats.setdefault(coordinate[0], np.zeros(4))
        values += (1, (location - target) ** 2, (reference - reference_target) ** 2, score - reference_score)
    return stats


def bootstrap(left, right, repetitions=2000):
    """Resample shared assets jointly across both methods and all paired fits."""
    stats = [prediction_stats(left[seed]["prediction_path"], right[seed]["prediction_path"]) for seed in SEEDS]
    assets = sorted(stats[0])
    if any(set(rows) != set(assets) for rows in stats):
        raise ValueError("Test assets must be shared across fits")
    data = np.array([[rows[asset] for asset in assets] for rows in stats])
    rng = np.random.RandomState(35111)
    weights = rng.multinomial(len(assets), np.full(len(assets), 1. / len(assets)), size=repetitions)
    normalized = np.einsum("ra,sam->rsm", np.concatenate((np.ones((1, len(assets))), weights)), data)
    normalized = normalized[:, :, 1:] / normalized[:, :, :1]
    values = np.stack((np.sqrt(normalized[:, :, 0]) - np.sqrt(normalized[:, :, 1]),
                       normalized[:, :, 2]), axis=-1).mean(axis=1)
    low, high = np.percentile(values[1:], [2.5, 97.5], axis=0)
    return dict(n_assets=len(assets), rmse_delta=values[0, 0], rmse_low=low[0], rmse_high=high[0],
                crps_delta=values[0, 1], crps_low=low[1], crps_high=high[1])


def pareto(rows, metric):
    eligible = [r for r in rows if math.isfinite(float(r[metric]))]
    front = []
    for row in eligible:
        x, y = float(row["parameters"]), float(row[metric])
        if any(float(r["parameters"]) <= x and float(r[metric]) <= y and
               (float(r["parameters"]) < x or float(r[metric]) < y) for r in eligible):
            continue
        front.append(row)
    return sorted(front, key=lambda r: float(r["parameters"]))


def plot_group(rows, figures, *, partial=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    suite, dataset = key(rows[0])[:2]
    specs = (
        ("accuracy", (("parameters", "rmse", True), ("parameters", "crps", True))),
        ("calibration", (("parameters", "picp90", False), ("parameters", "nmpiw90", False))),
        ("cost", (("train_seconds", "inference_seconds", False), ("parameters", "peak_rss_mib", False))),
    )
    labels = dict(parameters="Trainable parameters", rmse="RMSE", crps="CRPS", picp90="90% interval coverage",
                  nmpiw90="Normalized 90% interval width", train_seconds="Training time (s)",
                  inference_seconds="Prediction time (s)", peak_rss_mib="Peak worker RSS (MiB)")
    for name, panels in specs:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
        description = "completed seeds, incomplete groups" if partial else "five-seed means"
        fig.suptitle("{} · {} · {}".format(dataset, suite, description))
        for axis, (x, y, front) in zip(axes, panels):
            for backend, marker, color in (("pytorch", "o", "#475569"),
                                            ("torchquantum_statevector", "D", "#007a72")):
                eligible = [r for r in rows if r["backend"] == backend and math.isfinite(float(r[y]))]
                if eligible:
                    axis.scatter([float(r[x]) for r in eligible], [float(r[y]) for r in eligible],
                                 marker=marker, color=color, alpha=.8, label=backend)
            if front and not partial:
                points = pareto(rows, y)
                axis.plot([float(r[x]) for r in points], [float(r[y]) for r in points],
                          "--", color="#1e293b", linewidth=.9, label="Pareto front")
            if y == "picp90":
                axis.axhline(.9, color="#9a3412", linewidth=.9)
            axis.set(xlabel=labels[x], ylabel=labels[y], xscale="log")
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=7)
        suffix = "_partial" if partial else ""
        atomic(figures / ("{}_{}_{}{}.png".format(dataset, suite, name, suffix)),
               lambda path: fig.savefig(path, dpi=150, format="png"))
        plt.close(fig)


def main():
    results = OUT / "results"
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    manifest = json.loads((results / "manifest.json").read_text())
    with (results / "results_mean.csv").open(newline="") as stream:
        complete = [r for r in csv.DictReader(stream) if r["complete"] == "True"]
    groups, partial_rows = {}, []
    for row in manifest.values():
        if row["status"] != "succeeded" or row["suite"] == "smoke":
            continue
        metrics = verified(row)
        if metrics:
            groups.setdefault(key(row), {})[row["seed"]] = row
            partial_rows.append(dict(row, **metrics))
    complete = [r for r in complete if set(groups.get(key(r), {})) == set(SEEDS)]
    partial_rows = [r for r in partial_rows if len(groups[key(r)]) < len(SEEDS)]
    for _, members in itertools.groupby(sorted(partial_rows, key=key), key=lambda r: key(r)[:2]):
        plot_group(list(members), figures, partial=True)
    comparisons, fronts = [], []
    for (suite, dataset), members in itertools.groupby(sorted(complete, key=key), key=lambda r: key(r)[:2]):
        rows = list(members)
        plot_group(rows, figures)
        for metric in ("rmse", "crps"):
            fronts.extend(dict(row, objective=metric) for row in pareto(rows, metric))
        for candidate, control in itertools.product(rows, rows):
            if candidate["backend"] != "torchquantum_statevector" or control["backend"] != "pytorch":
                continue
            if suite == "sweep" and (candidate["budget"] != control["budget"] or
                    candidate["model"].rsplit("_", 1)[-1] != control["model"].rsplit("_", 1)[-1]):
                continue
            delta = bootstrap(groups[key(candidate)], groups[key(control)])
            comparisons.append(dict(delta, suite=suite, dataset=dataset, model=candidate["model"],
                                    config_id=candidate["config_id"], control=control["model"],
                                    control_config=control["config_id"],
                                    parameters=int(candidate["parameters"]),
                                    control_parameters=int(control["parameters"])))
    write_csv(results / "matched_pairs.csv", comparisons,
              ("suite", "dataset", "model", "config_id", "control", "control_config",
               "parameters", "control_parameters", "n_assets", "rmse_delta", "rmse_low", "rmse_high",
               "crps_delta", "crps_low", "crps_high"))
    write_csv(results / "pareto_fronts.csv", fronts,
              ("suite", "dataset", "model", "config_id", "objective", "parameters", "rmse", "crps"))
    reduced = [r for r in comparisons if r["parameters"] < r["control_parameters"]]
    better = [r for r in reduced if r["rmse_high"] < 0 and r["crps_high"] < 0]
    worse = [r for r in reduced if r["rmse_low"] > 0 or r["crps_low"] > 0]
    text = (
        "# Five-seed analysis\n\n"
        "{} validated groups and {} paired comparisons. Differences subtract the classical score from the "
        "quantum score. Intervals condition on the five fit/split pairs.\n\n"
        "Among {} comparisons with fewer quantum parameters, {} had both upper bounds below zero "
        "and {} had a lower bound above zero on at least one metric. All comparisons are exploratory. "
        "No equivalence margin was specified.\n"
    ).format(len(complete), len(comparisons), len(reduced), len(better), len(worse))
    atomic(figures / "README.md", lambda path: Path(path).write_text(text))
    primary = [r for r in manifest.values() if r["suite"] == "primary"]
    if primary and all(r["status"] in ("succeeded", "failed", "blocked") for r in primary):
        report = OUT / "REPORT.md"
        original = report.read_text().split("\n## Statistical analysis\n", 1)[0].rstrip()
        summary = text.split("\n\n", 1)[1]
        atomic(report, lambda path: Path(path).write_text(
            original + "\n\n## Statistical analysis\n\n" + summary))


if __name__ == "__main__":
    main()

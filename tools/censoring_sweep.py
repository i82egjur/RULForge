import json
from pathlib import Path
from tempfile import mkdtemp
import time

import numpy as np
import torch

from benchmarks.datasets.configuration import experiment_config

from benchmarks.datasets.loading import load_partitions
from benchmarks.datasets.censoring import apply_incremental_censoring
from rulforge.data.partitions import SensorPartitions
from tools._legacy import resolve_training_options
from rulforge.core.device import select_device
from tools._benchmark import make_trainer


def run_experiment(method, x_train, y_train, x_val, y_val, x_test, y_test, censored_prop,
                   feature_extractor=None, dataset_name=None, batch_size=None, config=None,
                   early_stopping=None, lr=None, comb=None, device=None, random_seed=None,
                   output_path=None, *, unlabelled=None):
    """Fit on training and validation data and score the supplied test partition."""
    resolved, extractor = resolve_training_options(method, dataset_name, config, batch_size,
                                                   early_stopping, lr, comb, feature_extractor, random_seed)
    validation_known = bool(dataset_name and dataset_name.startswith("FEMTO"))
    profile = resolved["training"]
    if validation_known and profile.get("prediction") == "similarity" and len(x_test[0]) == 1:
        from benchmarks.datasets.femto import load_femto
        _, _, _, _, x_test, y_test, _ = load_femto(int(dataset_name[-1]), test_history=True)
    if profile.get("graph_contract") == "STFA" and validation_known:
        from benchmarks.datasets.femto import FEMTO_SENSOR_ADJACENCY
        resolved["sensor_adjacency"] = resolved["sensor_adjacency"] or FEMTO_SENSOR_ADJACENCY

    data = SensorPartitions((x_train, y_train), (x_val, y_val), (x_test, y_test),
                            dataset_name, validation_labels_known=validation_known,
                            pretraining=unlabelled, shared_validation_runs=False)
    from benchmarks.datasets.censoring import simulated_variational_censoring

    if unlabelled is None:
        data = simulated_variational_censoring(data, method, censored_prop)
    started = time.monotonic()
    trainer = make_trainer(method, resolved, data, select_device(device), extractor, random_seed, dataset_name)
    trainer.fit()
    fitted = time.monotonic()
    metrics = resolved["evaluation"]["metrics"]
    # The legacy return value always includes RMSE, even when the report selects other metrics.
    if metrics is None and output_path is None:
        metrics = ["rmse"]
    if metrics is not None and "rmse" not in metrics:
        inputs = trainer.predict()
        from rulforge.evaluation import Evaluator
        score = Evaluator().evaluate(**inputs, metrics=["rmse"])["metrics"]["deterministic"]["rmse"]
        if output_path is not None:
            trainer.evaluate(output_path=output_path, metrics=metrics, prediction=inputs)
    else:
        result = trainer.evaluate(output_path=output_path, metrics=metrics)
        score = result["metrics"]["deterministic"]["rmse"]
    return float(score["value"]), fitted - started, time.monotonic() - fitted


def main():
    settings = experiment_config()
    output_root = Path("reports") / "experiments"
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix="incremental-", dir=str(output_root)))
    results = {}
    for seed in settings["seeds"]:
        results[seed] = {}
        for dataset in settings["datasets"]:
            print("\n>>> Procesando Dataset: {}".format(dataset))
            partitions = load_partitions(dataset, seed)
            x_raw, y_raw = partitions.train
            x_val, y_val = partitions.validation
            x_test, y_test = partitions.test
            proportions = settings["censor_fractions"].get(str(len(x_raw)), settings["default_censor_fractions"])
            censoring = {}
            censoring_rng = np.random.RandomState(seed)
            dataset_results = results[seed][dataset] = {}
            for prop in proportions:
                prop_results = dataset_results["{:.2f}".format(prop)] = {}
                windows, targets, censoring = apply_incremental_censoring(
                    x_raw, y_raw, censoring, prop, rng=censoring_rng)
                observed = [i for i in range(len(windows)) if i not in censoring]
                x_train = [windows[i] for i in observed]
                y_train = [targets[i] for i in observed]
                unlabelled = [windows[i] for i in censoring]

                print("  - Proporción {}".format(prop))
                np.random.seed(seed)
                torch.manual_seed(seed)
                for method in settings["models"]:
                    rmse, train_seconds, eval_seconds = run_experiment(
                        method, x_train, y_train, x_val, y_val, x_test, y_test, prop,
                        feature_extractor={} if dataset.startswith(("FEMTO", "XJU")) else None,
                        dataset_name=dataset, random_seed=seed,
                        unlabelled=unlabelled or None,
                        output_path=output_dir / str(seed) / dataset / "{:.2f}".format(prop) / (method + ".json"),
                    )
                    prop_results[method] = dict(
                        rmse=rmse, elapsed_train=train_seconds, elapsed_eval=eval_seconds)
                    print("    [OK] {}: RMSE = {:.4f}".format(method, rmse))

    with (output_dir / "summary.json").open("x") as stream:
        json.dump(results, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()

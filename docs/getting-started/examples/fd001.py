"""Run a one-epoch integration check on NASA C-MAPSS FD001."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from rulforge import evaluate_predictions
from rulforge.methods import AE, SSL, DirectRegression, HeteroscedasticRegression

SENSORS = [4, 5, 6, 9, 10, 11, 13, 14, 15, 16, 17, 19, 22, 23]
WINDOW = 30


def runs(table, asset_ids, center, scale, *, labelled=True):
    features, targets = [], []
    for asset in asset_ids:
        rows = table[table[:, 0] == asset]
        rows = rows[np.argsort(rows[:, 1])]
        sensors = ((rows[:, SENSORS] - center) / scale).astype(np.float32)
        features.append(np.stack([sensors[i:i + WINDOW]
                                  for i in range(len(rows) - WINDOW + 1)]))
        if labelled:
            targets.append((rows[-1, 1] - rows[WINDOW - 1:, 1]).astype(np.float32))
    return features, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory with the official FD001 text files")
    parser.add_argument("--method", choices=("lstm", "gaussian", "ae", "ssl"), default="lstm")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.pretrain_epochs < 1:
        parser.error("epoch counts must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    torch.set_num_threads(1)
    train_path = args.data / "train_FD001.txt"
    train_table = np.loadtxt(train_path)
    train_ids, valid_ids, unlabelled_ids = range(1, 71), range(71, 91), range(91, 101)
    training_rows = train_table[np.isin(train_table[:, 0], list(train_ids))][:, SENSORS]
    center, scale = training_rows.mean(axis=0), training_rows.std(axis=0)
    scale[scale == 0] = 1
    train = runs(train_table, train_ids, center, scale)
    valid = runs(train_table, valid_ids, center, scale)

    options = dict(epochs=args.epochs, batch_size=128, seed=args.seed, device=args.device)
    models = {
        "lstm": lambda: DirectRegression(model="lstm", **options),
        "gaussian": lambda: HeteroscedasticRegression(backbone="lstm", **options),
        "ae": lambda: AE(pretrain_epochs=args.pretrain_epochs, **options),
        "ssl": lambda: SSL(pretrain_epochs=args.pretrain_epochs, **options),
    }
    model = models[args.method]()
    fit_options = dict(validation_data=valid)
    if args.method == "ssl":
        fit_options["unlabelled"] = runs(train_table, unlabelled_ids, center, scale, labelled=False)[0]
    start = perf_counter()
    model.fit(*train, **fit_options)
    seconds = perf_counter() - start

    test_path, labels_path = args.data / "test_FD001.txt", args.data / "RUL_FD001.txt"
    test = np.loadtxt(test_path)
    # The shortest official test history has fewer than 30 cycles. Left-pad
    # with its first observed row so every official test asset is evaluated.
    terminal = []
    for asset in range(1, 101):
        rows = test[test[:, 0] == asset]
        rows = rows[np.argsort(rows[:, 1])]
        features = ((rows[-WINDOW:, SENSORS] - center) / scale).astype(np.float32)
        terminal.append(np.pad(features, ((WINDOW - len(features), 0), (0, 0)), mode="edge"))
    y_test = np.loadtxt(labels_path)
    forecast = model.predict(np.stack(terminal))
    assert forecast["y_pred"].shape == y_test.shape
    metrics = ["rmse", "nasa_score"]
    if args.method == "gaussian":
        metrics += ["crps", "picp", "mpiw"]
    scores = evaluate_predictions(y_true=y_test, **forecast, metrics=metrics,
                                  dataset={"name": "FD001", "protocol": "nasa"})
    assert all(value["status"] == "ok" for group in scores["metrics"].values()
               for value in group.values())
    protocol = ("one-epoch FD001 integration smoke"
                if args.epochs == args.pretrain_epochs == 1 else "FD001 configured run")
    print(json.dumps(dict(
        protocol=protocol, method=args.method, seed=args.seed,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        numpy=np.__version__, label_units="cycles",
        device=args.device, hardware=platform.machine() if args.device == "cpu" else
        torch.cuda.get_device_name(torch.cuda.current_device()),
        python=platform.python_version(), pytorch=torch.__version__, window=WINDOW,
        train_assets=list(train_ids), validation_assets=list(valid_ids),
        unlabelled_assets=list(unlabelled_ids) if args.method == "ssl" else [],
        test_assets=list(range(1, 101)), normalization="train-only sensor z-score",
        censoring="none during fit; official truncated test histories",
        hashes={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (train_path, test_path, labels_path)},
        seconds=seconds, parameters=sum(p.numel() for p in model.network.parameters()
                                       if p.requires_grad),
        hyperparameters=model.network.rul_config, metrics=scores["metrics"]),
        default=str, allow_nan=False))


if __name__ == "__main__":
    main()

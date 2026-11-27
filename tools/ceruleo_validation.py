"""Run the CeRULEo port smoke protocol on the existing dataset readers.

Run one model at a time with python -m tools.ceruleo_validation MODEL.
"""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rulforge import experiment, load_model
from rulforge.data.loading import load_partitions


def _subsample(split):
    features, targets = split
    indices = [np.linspace(0, len(run) - 1, min(len(run), 8), dtype=int) for run in features]
    return ([run[index] for run, index in zip(features, indices)],
            [np.asarray(run)[index] for run, index in zip(targets, indices)])


def smoke(model, dataset, output, device, seed=0):
    """Fit one epoch on ordered window subsets and score the complete test split."""
    original = load_partitions(dataset)
    partitions = replace(original, train=_subsample(original.train),
                         validation=_subsample(original.validation))
    run = experiment(model, dataset, partitions=partitions, device=device, seed=seed,
                     overrides={"epochs": 1})

    extractor = getattr(run.model, "feature_extractor", None)
    assert (extractor is not None) == (dataset == "FEMTO1")
    extraction_batches = []
    if extractor is not None:
        hook = extractor.register_forward_hook(
            lambda module, inputs, result: extraction_batches.append(inputs[0].size(0)))
    before = [parameter.detach().clone() for parameter in run.model.parameters()]
    run.fit()
    if extractor is not None:
        assert len(extraction_batches) == len(run.loaders.train) + len(run.loaders.validation)
        extraction_batches.clear()
    assert any(not torch.equal(initial, current) for initial, current in
               zip(before, run.model.parameters())), "Optimizer did not update a parameter"
    history = run.history[-1]
    assert np.isfinite([history["training_loss"], history["validation"]]).all()
    prediction = run.predict()
    if extractor is not None:
        hook.remove()
        assert len(extraction_batches) == len(run.loaders.test)
        assert sum(extraction_batches) == len(prediction["y_true"])
    assert np.isfinite(prediction["y_pred"]).all()
    assert np.isfinite(prediction["representations"]).all()
    expected = np.concatenate(partitions.test[1]).reshape(-1)
    np.testing.assert_allclose(prediction["y_true"], expected, atol=1e-4)
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "test.pt"
        run.save_checkpoint(checkpoint)
        restored = load_model(checkpoint, partitions=partitions, device=device)
        after = restored.predict()
        for key, value in run.model.state_dict().items():
            assert torch.equal(value, restored.model.state_dict()[key]), key
        scale = run.loaders.scale or 1.
        np.testing.assert_allclose(prediction["y_pred"] / scale, after["y_pred"] / scale,
                                   atol=1e-6, rtol=1e-6)
        for name, auxiliary in prediction.get("auxiliary", {}).items():
            np.testing.assert_allclose(auxiliary["y_pred"], after["auxiliary"][name]["y_pred"],
                                       atol=1e-6, rtol=1e-6)
    report_path = output / dataset / (model + ".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = run.evaluate(prediction=prediction, output_path=report_path)
    assert json.loads(report_path.read_text())["sample_count"] == len(expected)
    if model == "MultiTaskRUL":
        failure = report["auxiliary"]["failure"]
        assert failure["sample_count"] == len(expected)
        assert all(metric["status"] == "ok" for metric in failure["metrics"].values())
    for entry in report["metrics"]["probabilistic"].values():
        assert entry["value"] is None
    deterministic = report["metrics"]["deterministic"]
    score = "nasa_score" if dataset == "FD001" else "phm2012_score"
    assert all(deterministic[name]["status"] == "ok" for name in ("rmse", "mae", score))
    return dict(model=model, status="PASSED", device=device, seed=seed, epochs=1,
                train_windows=sum(len(run) for run in partitions.train[0]),
                validation_windows=sum(len(run) for run in partitions.validation[0]),
                test_windows=len(expected), parameters=sum(p.numel() for p in run.model.parameters()),
                training_loss=history["training_loss"], validation_loss=history["validation"],
                rmse=deterministic["rmse"]["value"], mae=deterministic["mae"]["value"],
                score=deterministic[score]["value"], report=str(report_path))


def _write_row(path, row):
    rows = {}
    if path.exists():
        with path.open(newline="") as stream:
            rows.update((item["model"], dict(item, seed=item.get("seed", 0)))
                        for item in csv.DictReader(stream))
    rows[row["model"]] = row
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", choices=("FD001", "FEMTO1"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for dataset in ((args.dataset,) if args.dataset else ("FD001", "FEMTO1")):
        result = smoke(args.model, dataset, args.reports / "ceruleo_evaluation", args.device, args.seed)
        score = "nasa_score" if dataset == "FD001" else "phm2012_score"
        result[score] = result.pop("score")
        _write_row(args.reports / ("ceruleo_{}_results.csv".format(dataset.lower())), result)
        print(dataset, result, flush=True)


if __name__ == "__main__":
    main()

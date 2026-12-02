"""Sequential smoke validation for native event-time forecasts on raw FD001."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulforge import Evaluator, evaluate_predictions
from rulforge.evaluation import native
from rulforge.data import SurvivalTarget
from rulforge.methods import CoxPH, DeepHit, DiscreteWeibullRUL, WeibullRUL


SEED = 1701
LANDMARK = 30
WINDOW = 12
TRAIN, VALIDATION, TEST = (24, 8, 12)
METRICS = ["rmse", "mae", "nasa_score", "nll", "crps", "picp", "nmpiw",
           "survival_concordance", "integrated_brier_score", "rmsce"]


def small_lstm():
    return dict(name="lstm", hyperparameters=dict(hidden_dim=8, num_layers=1))


def chu_encoder():
    return dict(name="recurrent_projection", hyperparameters=dict(
        convolution_layers=1, convolution_width=4, recurrent_widths=[8],
        projection_shape=[4, 4], dense_widths=[8], dropout=0., kernel_size=3, pool_size=2,
        dense_activation="relu"))


def methods():
    return OrderedDict([
        ("weibull", (WeibullRUL, lambda: {})),
        ("weibull_discrete", (DiscreteWeibullRUL, lambda: {})),
        ("cox_ph", (CoxPH, lambda: {})),
        ("deephit", (DeepHit, lambda: dict(bins=8, likelihood_weight=.5, sigma=.1))),
        ("chu_cnn_lstm", (DiscreteWeibullRUL, lambda: dict(encoder=chu_encoder()))),
    ])


def load_units(path):
    values = np.loadtxt(str(path))
    ids = np.unique(values[:, 0]).astype(int)
    assert values.shape == (20631, 26) and len(ids) == 100
    result = {asset: values[values[:, 0] == asset] for asset in ids}
    for rows in result.values():
        np.testing.assert_array_equal(rows[:, 1], np.arange(1, len(rows) + 1))
    return result


def observed_prefixes(units, asset_ids, censor, rng):
    result = []
    for asset in asset_ids:
        raw = units[asset]
        # An assigned administrative time uses only the seed and split order.
        # The per-unit data source stops naturally when failure occurs first.
        stop = int(rng.randint(60, 151)) if censor and rng.rand() < .50 else len(raw)
        prefix = raw[:stop]
        event = int(stop >= len(raw))
        result.append((asset, prefix, event))
    return result


def windows(prefixes, mean, scale):
    inputs, targets = [], []
    for asset, rows, event in prefixes:
        endpoint = rows[-1, 1]
        assert endpoint >= LANDMARK
        z = (rows[LANDMARK-WINDOW:LANDMARK, 5:] - mean) / scale
        inputs.append(z[None].astype(np.float32))
        targets.append(SurvivalTarget.from_endpoint(int(asset), LANDMARK, endpoint, event))
    return inputs, targets


def cohorts(path, censor):
    units = load_units(path)
    train, validation, test, _ = np.split(np.random.RandomState(SEED).permutation(sorted(units)),
                                          [TRAIN, TRAIN + VALIDATION, TRAIN + VALIDATION + TEST])
    assert not set(train) & set(validation) and not set(train) & set(test) and not set(validation) & set(test)
    train_rows, va_rows, te_rows = [
        observed_prefixes(units, ids, censor, np.random.RandomState(SEED + offset))
        for ids, offset in ((train, 1), (validation, 2), (test, 3))
    ]
    normalizer = np.concatenate([rows[:LANDMARK, 5:] for _, rows, _ in train_rows])
    mean = normalizer.mean(axis=0)
    spread = normalizer.std(axis=0)
    spread = np.where(spread > 1e-10, spread, 1.)
    splits = [windows(rows, mean, spread) for rows in (train_rows, va_rows, te_rows)]
    if censor:
        assert all(0 < sum(y.event for y in target) < len(target) for _, target in splits)
        for asset, rows, event in train_rows + va_rows + te_rows:
            if not event:
                assert len(rows) < len(units[asset]) and rows[-1, 1] == len(rows)
    truth = windows(observed_prefixes(units, test, False, np.random.RandomState(SEED)), mean, spread)
    np.testing.assert_array_equal(truth[0], splits[2][0])
    return splits, truth


def assert_prediction(distribution):
    horizon = distribution.training_horizon
    grid = np.linspace(0, horizon, 65)
    survival = distribution.survival(grid)
    np.testing.assert_allclose(survival[:, 0], 1.)
    assert np.isfinite(survival).all() and (survival >= 0.).all() and (survival <= 1.).all()
    assert (np.diff(survival, axis=1) <= 1e-12).all()
    np.testing.assert_allclose(distribution.cdf(grid), 1. - survival)
    assert (distribution.hazard(grid[1:]) >= 0.).all()
    assert np.isfinite(distribution.restricted_mean(horizon)).all()
    median = distribution.median()
    for row in np.flatnonzero(np.isfinite(median)):
        assert distribution.survival(median[row], rows=[row])[0, 0] <= .5 + 1e-10
    if distribution.horizon is not None:
        assert np.isnan(distribution.mean()).all()
        assert np.isnan(distribution.survival([horizon + 1])).all()
        np.testing.assert_allclose(distribution.tail_mass, survival[:, -1], rtol=1e-12, atol=0.)
    else:
        assert np.isfinite(distribution.mean()).all()
    return grid


def describe(split):
    x, targets = split
    return dict(unit_ids=[y.asset_id for y in targets], units=len(targets),
                windows=len(x), observed_events=sum(y.event for y in targets))


def validate(name, specification, censor, data_path, directory, device):
    constructor, options_factory = specification
    (train, validation, test), truth = cohorts(data_path, censor)
    torch.manual_seed(SEED)
    options = dict(epochs=1, batch_size=8, lr=.003, seed=SEED, device=device, encoder=small_lstm())
    options.update(options_factory())
    model = constructor(**options)
    model.fit(*train, landmark=LANDMARK, validation_data=validation)
    assert np.isfinite(model.history[-1]["train_loss"])
    assert np.isfinite(model.history[-1]["max_abs_gradient"]) and model.history[-1]["max_abs_gradient"] > 0.
    with torch.no_grad():
        output = model.network(torch.from_numpy(test[0][0]).to(device))
        assert output.dim() == 2 and output.size(0) == 1 and torch.isfinite(output).all().item()
    observed = model._predict(*test, landmark=LANDMARK)
    forecast = model._predict(*truth)
    grid = assert_prediction(forecast["distribution"])
    effective = dict(metrics=METRICS, dataset="FD001", random_seed=SEED, model_name=name)
    truth_path = directory / "held_out_truth.json"
    test_path = directory / "observed_outcomes.json"
    report = evaluate_predictions(**forecast, **effective, output_path=truth_path)
    observed_scores = evaluate_predictions(**observed, **effective, output_path=test_path)
    probability = report["metrics"]["probabilistic"]
    assert report["metrics"]["deterministic"]["rmse"]["status"] == "ok"
    assert probability["survival_concordance"]["status"] == "ok"
    assert probability["integrated_brier_score"]["status"] == "ok"
    assert probability["rmsce"]["status"] == "not_applicable" and probability["rmsce"]["value"] is None
    if name in ("cox_ph", "cox_cc", "cox_time"):
        raw = Evaluator().evaluate(**forecast, metrics=["nll"])
        assert np.isnan(raw["metrics"]["probabilistic"]["nll"]["value"])
    if censor:
        assert observed_scores["predictive_distribution"]["right_censored"] > 0
    checkpoint = directory / "model.pt"
    assert not checkpoint.exists()
    model.save_checkpoint(checkpoint)
    options.update(options_factory())
    restored = constructor(**options).load_checkpoint(checkpoint)
    result = restored.predict(test[0])
    np.testing.assert_array_equal(result["y_pred"], forecast["y_pred"])
    np.testing.assert_array_equal(result["distribution"].survival(grid), forecast["distribution"].survival(grid))
    original = model._trainer.fitted
    restored_state = restored._trainer.fitted
    for key in original:
        if key in ("baseline", "censoring") and original[key] is not None:
            for a, b in zip(original[key], restored_state[key]):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(original[key], restored_state[key])
    evidence = dict(method=name, mode="censored" if censor else "complete",
                    seed=SEED, device=device, torch=torch.__version__, epochs=1, batch_size=8, lr=.003,
                    window_size=WINDOW, landmark=LANDMARK, train=describe(train), validation=describe(validation),
                    test=describe(test), held_out_truth=describe(truth), metrics=METRICS,
                    history=model.history, outputs=[str(truth_path), str(test_path), str(checkpoint)],
                    checks=dict(public_constructor=True, forward=True, finite_backward=True, fd001_fit=True,
                                inference=True, evaluation=True, checkpoint_reload=True))
    (directory / "evidence.json").write_text(json.dumps(native(evidence), allow_nan=False, indent=2) + "\n")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to raw train_FD001.txt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--method", choices=tuple(methods()), action="append")
    args = parser.parse_args()
    if args.data.name != "train_FD001.txt":
        parser.error("Only the raw FD001 training file is supported for this smoke check")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in k40")
    torch.set_num_threads(1)
    candidates = args.method if args.method else methods()
    for name in candidates:
        for censor in (False, True):
            mode = "censored" if censor else "complete"
            directory = args.output / name / mode
            directory.mkdir(parents=True, exist_ok=False)
            evidence = validate(name, methods()[name], censor, args.data, directory, args.device)
            print("{} {} {} | train {}/{} events | validation {}/{} | test {}/{} | {}".format(
                name, mode, args.device, evidence["train"]["observed_events"], TRAIN,
                evidence["validation"]["observed_events"], VALIDATION, evidence["test"]["observed_events"], TEST,
                directory / "evidence.json"), flush=True)


if __name__ == "__main__":
    main()

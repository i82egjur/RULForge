"""Capture and compare bounded CPU CVAE/RVAE reference cases."""
import argparse
import csv
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tools._benchmark import experiment, load_model
from rulforge.data import SensorPartitions
from rulforge.components.generic.losses.variational import standard_kl_logvar

# Keep baseline keys and filenames for the archived comparison.
SELECTORS = {
    "cvae": "cvae:feature-gru-frozen",
    "rvae": "rvae:joint-reconstruction",
    "rvae_nahuel": "rve",
}
ARRAYS = {}

def fixture(family, name):
    if name == "synthetic":
        rng = np.random.RandomState(17)
        def split(lengths, ends):
            return ([rng.randn(n, 30, 14).astype("f") for n in lengths],
                    [np.arange(n + e - 1, e - 1, -1, dtype="f") for n, e in zip(lengths, ends)])
        train = split((6, 7, 8, 9), (1, 0, 4, 5))
        return SensorPartitions(train, split((5, 6), (1, 0)), split((5, 6), (4, 5)), dataset="FD001")
    from benchmarks.datasets.loading import load_partitions
    original = load_partitions("FD001", 17)
    def trim(split, count, censor):
        xs, ys = split
        features, labels = [], []
        for i in range(count):
            end = len(ys[i]) - (4 if censor and i >= 2 else 0)
            start = end - (5 + i)
            features.append(xs[i][start:end])
            labels.append(ys[i][start:end])
        return features, labels
    return SensorPartitions(trim(original.train, 4, family == "cvae"),
                            trim(original.validation, 2, False), trim(original.test, 2, False),
                            dataset="FD001")

def digest(x):
    if torch.is_tensor(x):
        return digest(x.detach().cpu().numpy())
    if isinstance(x, np.ndarray):
        checksum = hashlib.sha256(x.tobytes()).hexdigest()
        if checksum not in ARRAYS:
            ARRAYS[checksum] = x.copy()
        return [list(x.shape), str(x.dtype), checksum]
    if isinstance(x, dict):
        return {k: digest(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [digest(v) for v in x]
    return x

def state(model):
    return digest(model.state_dict())

def probe(model, method, x):
    model.eval()
    with torch.no_grad():
        torch.manual_seed(187)
        if method.startswith("cvae"):
            _, representation = model.predict_with_representation(x)
            pred = model(x)
            reconstruct = getattr(model, "reconstruct", None)
            if reconstruct is None:
                reconstruct = model.forward_vae  # The original latent-mean class.
            sampled, mean, logvar = reconstruct(x, sample=True)
            deterministic = reconstruct(x, sample=False)[0]
            return dict(forward=pred, latents=(representation, mean, logvar),
                        reconstruction=(sampled, deterministic))
        if method == "rvae":
            pred, latent = model(x, n_samples=5)
            deterministic, mean, scale = model.reconstruct(x, sample=False)
            sampled = model.reconstruct(x)[0]
            return dict(forward=pred, latents=(latent, mean, scale),
                        reconstruction=(sampled, deterministic))
        x = x.clone()
        x[0, 1] = x[1, -3:] = x[-1, :] = -99.
        captured = []
        hook = model.regressor.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        try:
            pred, mean, logvar = model(x, n_samples=5, return_latent=True)
        finally:
            hook.remove()
        return dict(forward=pred, latents=(captured[0], mean, logvar), reconstruction=None)

def train(run):
    records = {}
    run._build_dataloaders()
    preparation, downstream = run._stages()
    for stages in (preparation, downstream):
        for stage in stages:
            torch.manual_seed(213)
            model = stage.model
            model.train()
            params = list(stage.parameters(model))
            if stage.start_epoch:
                stage.start_epoch(1)
            batches = iter(stage.train)
            if stage.name == "joint_reconstruction":
                # Exercise both CRPS masking and the reconstruction/KL terms.
                batch = next(item for item in batches if 0 < int(item[2].sum()) < len(item[2]))
            else:
                batch = next(batches)
            optimizer, _ = stage.optimization.configure(params)
            for parameter in model.parameters():
                parameter.grad = None
            parts = {}

            def measured(name, loss):
                def wrapped(*args, **kwargs):
                    result = loss(*args, **kwargs)
                    parts[name] = result.item()
                    return result
                return wrapped

            with ExitStack() as probes:
                mse = probes.enter_context(patch("rulforge.components.generic.losses.variational.F.mse_loss",
                                                 wraps=torch.nn.functional.mse_loss))
                kl = probes.enter_context(patch("rulforge.components.generic.losses.variational.standard_kl_logvar",
                                                wraps=standard_kl_logvar))
                if stage.name == "joint_reconstruction":
                    probes.enter_context(patch.object(run, "pretraining_loss",
                                                      measured("reconstruction_mse", run.pretraining_loss)))
                    probes.enter_context(patch.object(run, "regression_loss", measured("crps", run.regression_loss)))
                    probes.enter_context(patch.dict(run.auxiliary_losses,
                                                    kl=measured("sampled_kl", run.auxiliary_losses["kl"])))
                value = run._training_step(stage, batch, optimizer)
            if kl.call_args is not None:
                mean, logvar = kl.call_args[0][:2]
                parts["analytic_kl_as_used"] = standard_kl_logvar(*kl.call_args[0], **kl.call_args[1]).item()
                parts["latent_axis_kl"] = standard_kl_logvar(mean, logvar, dim=-1).item()
                parts["mse"] = torch.nn.functional.mse_loss(*mse.call_args[0], **mse.call_args[1]).item()
                if mean.dim() == 3:
                    parts["time_steps"], parts["latent_width"] = mean.shape[1:]
            elif stage.name == "regression":
                parts["point_loss"] = value
            gradients = {k: p.grad for k, p in model.named_parameters()}
            records[stage.name] = dict(loss=value, components=parts, batch=digest(batch), gradients=digest(gradients),
                                       post_update=state(model), optimizer=digest(list(optimizer.state.values())),
                                       optimizer_parameters=sum(p.numel() for p in params if p.requires_grad))
            model.eval()
            torch.manual_seed(456)
            with torch.no_grad():
                records[stage.name]["validation"] = float(stage.validate(model))
    return records

def capture(mode, root, fd001):
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cases = ("synthetic", "FD001") if fd001 else ("synthetic",)
    results = {}
    for case in cases:
        for method, selector in SELECTORS.items():
            family = "cvae" if method.startswith("cvae") else "rvae"
            partitions = fixture(family, case)
            x = torch.tensor(np.concatenate(partitions.validation[0])[:4], dtype=torch.float32)
            from benchmarks.datasets.censoring import simulated_variational_censoring

            partitions = simulated_variational_censoring(partitions, method, 0.50)
            overrides = dict(epochs=1, batch_size=4)
            if family == "cvae":
                overrides["pretrain_epochs"] = 1
            run = experiment(method if mode == "before" else selector, "FD001", overrides=overrides,
                             seed=415, device="cpu", partitions=partitions)
            file = root / f"{case}-{method}"
            total = sum(p.numel() for p in run.model.parameters())
            trainable = sum(p.numel() for p in run.model.parameters() if p.requires_grad)
            counts = {name: (sum(p.numel() for p in module.parameters()),
                             sum(p.numel() for p in module.parameters() if p.requires_grad))
                      for name, module in run.model.named_children()}
            initial_flags = {key: p.requires_grad for key, p in run.model.named_parameters()}
            row = dict(parameters=[total, trainable], component_counts=counts, initial=state(run.model))
            if mode == "before":
                torch.save(run.model.state_dict(), file.with_suffix(".initial.pt"))
            else:
                run.model.load_state_dict(torch.load(file.with_suffix(".initial.pt"), map_location="cpu"), strict=True)
            row.update(digest(probe(run.model, method, x)))
            row["stages"] = train(run)
            torch.manual_seed(654)
            row["forecast"] = digest(run.predict())
            if mode == "before":
                run.save_checkpoint(file.with_suffix(".pt"))
            else:
                restored = load_model(file.with_suffix(".pt"), partitions=partitions, device="cpu")
                row["restored_state"] = state(restored.model)
                torch.manual_seed(654)
                row["restored_forecast"] = digest(restored.predict())
                saved = torch.load(file.with_suffix(".pt"), map_location="cpu")
                row["restored_trainability"] = saved["trainable"]["model"] == {
                    key: p.requires_grad for key, p in restored.model.named_parameters()
                }
                restored.model.load_state_dict(torch.load(file.with_suffix(".initial.pt"), map_location="cpu"))
                for key, p in restored.model.named_parameters():
                    p.requires_grad_(initial_flags[key])
                row["restored_stages"] = train(restored)
            row["trained"] = state(run.model)
            results[f"{case}/{method}"] = row
            print(case, method, row["parameters"], {s:r["loss"] for s,r in row["stages"].items()}, flush=True)
    (root / (mode + ".json")).write_text(json.dumps(results, indent=2))
    np.savez(str(root / mode), **ARRAYS)


def compare(root, output):
    before, after = (json.loads((root / (mode + ".json")).read_text()) for mode in ("before", "after"))
    with np.load(str(root / "before.npz")) as old_arrays, np.load(str(root / "after.npz")) as new_arrays:
        compare_captures(before, after, old_arrays, new_arrays, output)


def compare_captures(before, after, old_arrays, new_arrays, output):
    if before.keys() != after.keys():
        raise ValueError("Capture the same fixtures in both checkouts")
    failures = []
    rows = []
    atol, rtol = 1e-6, 1e-5

    def close(left, right):
        if left == right:
            return True, 0.
        if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
            values = [close(item, right[key]) for key, item in left.items()]
        elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            if (len(left) == 3 and isinstance(left[2], str) and len(left[2]) == 64
                    and left[2] in old_arrays and right[:2] == left[:2]):
                a = np.frombuffer(old_arrays[left[2]].tobytes(), dtype=left[1]).reshape(left[0])
                b = np.frombuffer(new_arrays[right[2]].tobytes(), dtype=right[1]).reshape(right[0])
                if a.dtype.kind != "f" or not np.isfinite(a).all() or not np.isfinite(b).all():
                    return False, None
                return bool(np.allclose(b, a, atol=atol, rtol=rtol)), float(np.max(np.abs(b - a)))
            values = [close(a, b) for a, b in zip(left, right)]
        elif isinstance(left, float) and isinstance(right, float):
            return math.isclose(left, right, abs_tol=atol, rel_tol=rtol), abs(left - right)
        else:
            return False, None
        errors = [error for _, error in values if error is not None]
        return all(matches for matches, _ in values), max(errors) if errors else None

    def value(item):
        if isinstance(item, (dict, list)):
            return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
        return item

    def check(checkpoint, stage, field, left, right, can_change=False):
        equivalent, error = close(left, right)
        if left is None and right is None:
            verdict = "not applicable"
        elif left == right:
            verdict = "exact"
        elif can_change:
            verdict = "intentional KL correction or downstream effect"
        elif equivalent:
            verdict = "within tolerance"
        else:
            verdict = "failed"
            failures.append((case, method, checkpoint, stage, field))
        rows.append([case, method, checkpoint, stage, field, value(left), value(right), error, verdict])

    for key, old in before.items():
        case, method = key.split("/")
        if method not in SELECTORS:
            continue
        new = after[key]
        cvae = method.startswith("cvae")
        for index, label in enumerate(("total parameters", "trainable parameters")):
            check("same initial weights", "", label, old["parameters"][index], new["parameters"][index])
        for field in ("component_counts", "initial", "forward", "latents", "reconstruction"):
            check("same initial weights", "", field, old[field], new[field])
        check("historical checkpoint", "", "strict loaded weights", old["trained"], new["restored_state"])
        check("historical checkpoint", "", "trainability flags match", True, new["restored_trainability"])
        check("historical checkpoint", "", "predictive outputs", old["forecast"], new["restored_forecast"])
        check("new default", "", "predictive outputs after updates", old["forecast"], new["forecast"], cvae)

        for stage, reference in old["stages"].items():
            for comparison, result in (("new default", new["stages"][stage]),
                                       ("historical objective replay", new["restored_stages"][stage])):
                correction = cvae and comparison == "new default"
                for field in ("batch", "optimizer_parameters", "loss", "gradients", "post_update",
                              "optimizer", "validation"):
                    check(comparison, stage, field, reference[field], result[field],
                          correction and field not in ("batch", "optimizer_parameters"))
                for field in reference["components"]:
                    check(comparison, stage, field, reference["components"][field], result["components"][field],
                          correction and field in ("analytic_kl_as_used", "point_loss"))
                if correction and stage == "reconstruction":
                    # The before capture computes the independently reduced reference
                    # from the same moments, before either optimizer can update them.
                    check(comparison, stage, "analytic KL equals latent-axis reference",
                          reference["components"]["latent_axis_kl"], result["components"]["analytic_kl_as_used"])
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("dataset", "method", "comparison", "stage", "check", "before", "after",
                         "max_abs_error", "result"))
        writer.writerows(rows)
    if failures:
        raise AssertionError(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("before", "after", "compare"))
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--fd001", action="store_true", help="Use FD001 from RUL_DATASETS_DATA_ROOT")
    parser.add_argument("--csv", type=Path, help="Write comparison rows to this file")
    args = parser.parse_args()
    if args.mode == "compare":
        if args.csv is None:
            parser.error("compare requires --csv")
        compare(args.workspace, args.csv)
    else:
        capture(args.mode, args.workspace, args.fd001)


if __name__ == "__main__":
    main()

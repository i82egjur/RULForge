"""Capture exact CPU references in two checkouts for the architecture consolidation.

Run this module with an output directory from each checkout (or put the
historical checkout first on PYTHONPATH). Compare the resulting JSON files.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import torch

from rulforge import method_catalog
from tools._benchmark import available_methods, experiment, load_model
from benchmarks.datasets.configuration import load_config
from rulforge.data import SensorPartitions
from rulforge.components._registry import build_decoder, build_encoder, build_regressor

# Reuse the public factory inputs and shape checks from the registry tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_architectures import ArchitectureTest, tensors


_ARRAYS = {}


def digest(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        checksum = hashlib.sha256(value.tobytes()).hexdigest()
        _ARRAYS.setdefault(checksum, value.copy())
        return [str(value.dtype), list(value.shape), checksum]
    if isinstance(value, dict):
        return {str(key): digest(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [digest(item) for item in value]
    if isinstance(value, np.generic):
        return digest(value.item())
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    raise TypeError(type(value))


def compare_references(reference_path, current_path):
    """Compare dynamic values with FP32 tolerances and exact discrete contracts."""
    references = json.loads(reference_path.read_text())
    current = json.loads(current_path.read_text())
    assert set(references) == set(current)
    atol, rtol = 1e-6, 1e-5
    with np.load(str(reference_path.with_suffix(".npz"))) as old_arrays, np.load(
            str(current_path.with_suffix(".npz"))) as new_arrays:
        def compare(expected, actual, path, result):
            if expected == actual:
                return
            result["exact"] = False
            if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
                for key, value in expected.items():
                    compare(value, actual[key], path + "/" + key, result)
                return
            if (isinstance(expected, list) and len(expected) == 3
                    and isinstance(expected[2], str) and len(expected[2]) == 64 and expected[2] in old_arrays):
                if not isinstance(actual, list) or len(actual) != 3 or expected[:2] != actual[:2]:
                    result["failures"].append(path)
                    return
                a = np.frombuffer(old_arrays[expected[2]].tobytes(), dtype=expected[0]).reshape(expected[1])
                b = np.frombuffer(new_arrays[actual[2]].tobytes(), dtype=actual[0]).reshape(actual[1])
                if a.dtype.kind != "f" or not np.isfinite(a).all() or not np.isfinite(b).all():
                    result["failures"].append(path)
                    return
                result["max_abs_error"] = max(result["max_abs_error"], float(np.abs(a - b).max()))
                if not np.allclose(b, a, rtol=rtol, atol=atol):
                    result["failures"].append(path)
                return
            if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
                for index, (value, observed) in enumerate(zip(expected, actual)):
                    compare(value, observed, path + "/" + str(index), result)
                return
            if isinstance(expected, float) and isinstance(actual, float):
                delta = abs(expected - actual)
                result["max_abs_error"] = max(result["max_abs_error"], delta)
                if math.isclose(expected, actual, rel_tol=rtol, abs_tol=atol):
                    return
            result["failures"].append(path)

        summary = {}
        for name, before in references.items():
            after = current[name]
            summary[name] = fields = {}
            for field, value in before.items():
                result = dict(exact=True, max_abs_error=0., failures=[])
                compare(value, after.get(field), field, result)
                fields[field] = result
            if "forecast" in before and "restored_forecast" in after:
                result = dict(exact=True, max_abs_error=0., failures=[])
                compare(before["forecast"], after["restored_forecast"], "restored_forecast", result)
                fields["restored_forecast"] = result
            fields["historical_checkpoint"] = after.get("historical_checkpoint", False)
    return summary


def state(module):
    return {
        "parameters": sum(p.numel() for p in module.parameters()),
        "trainability": {key: p.requires_grad for key, p in module.named_parameters()},
        "keys": list(module.state_dict()),
        "state": digest(module.state_dict()),
    }


def topology(module):
    # Check the operations and their positions, ignoring container class names.
    return [(key, repr(layer).splitlines()[0]) for key, layer in module.named_modules()
            if not list(layer.children()) and (key or isinstance(layer, torch.nn.Linear))]


class Capture(ArchitectureTest):
    def check_module(self, builder, name, settings, args, expected, device, width=None):
        torch.manual_seed(415)
        module = builder(name, **settings)
        label = builder.__name__[6:] + "/" + name
        if label in self.results:
            label += "/" + self.case
        path = self.checkpoints / (label.replace("/", "_") + ".pt")
        initial_path = path.with_suffix(".initial.pt")
        initial = state(module)
        for attr in ("output_kind", "input_kind", "prediction_kind", "output_size"):
            if hasattr(module, attr):
                initial[attr] = getattr(module, attr)
        initial["topology"] = topology(module)
        initial["options"] = settings
        if self.write_checkpoints:
            torch.save(module.state_dict(), str(initial_path))
        else:
            module.load_state_dict(torch.load(str(initial_path), map_location="cpu"), strict=True)
        optimizer = torch.optim.Adam(module.parameters(), lr=0.001)
        values = {}

        def hook(key):
            def record(layer, inputs, output):
                values.setdefault(key, []).append(digest(output))
            return record

        handles = [layer.register_forward_hook(hook(key)) for key, layer in module.named_modules()
                   if key and not list(layer.children())]
        torch.manual_seed(187)
        outputs = module(*args)
        flat = list(tensors(outputs))
        self.assertEqual([tuple(x.shape) for x in flat], expected)
        loss = sum((x - 0.3).pow(2).mean() for x in flat)
        loss.backward()
        gradients = {key: digest(p.grad) for key, p in module.named_parameters()}
        optimizer.step()
        updated = state(module)
        for handle in handles:
            handle.remove()
        first = digest(outputs)
        torch.manual_seed(188)
        next_draw = digest(module(*args))
        module.eval()
        torch.manual_seed(187)
        evaluated = digest(module(*args))
        extra = {}
        if hasattr(module, "sequence"):
            extra["sequence"] = digest(module.sequence(*args))
        if hasattr(module, "distribution_parameters") and len(args) == 1:
            extra["moments"] = digest(module.distribution_parameters(args[0], args[0].abs()))
        self.results[label] = dict(initial=initial, outputs=first, intermediate=values,
                                  loss=loss.item(), gradients=gradients, updated=updated,
                                  second_draw=next_draw, evaluation=evaluated, extra=extra)
        if self.write_checkpoints:
            torch.save(module.state_dict(), str(path))
        else:
            saved = torch.load(str(path), map_location="cpu")
            module.load_state_dict(saved, strict=True)
            self.results[label]["historical_checkpoint"] = (
                list(saved) == list(module.state_dict())
                and all(torch.equal(module.state_dict()[key], value) for key, value in saved.items()))


def capture_components(capture):
    capture.check_architectures("cpu")
    torch.manual_seed(187)
    vector, signal = torch.randn(3, 4), torch.randn(3, 8, 4)
    cases = [
        (build_regressor, "affine", dict(input_dim=4, hidden_dims=[]), (vector,), [(3, 1)]),
        (build_regressor, "dense_column", dict(input_dim=4, named=True, inplace=False,
                                              hidden_dims=[6, 3], dropout=.25), (vector,), [(3, 1)]),
        (build_regressor, "recurrent_mlp", dict(input_dim=4, output_activation="sigmoid"), (vector,), [(3,)]),
        (build_regressor, "contrastive_mlp", dict(input_dim=4, hidden_dims=(7, 3), dropout=.3,
                                                 activation="ELU"), (vector,), [(3,)]),
        (build_regressor, "mlp", dict(input_dim=4, hidden_dims=[5, 6], glorot_init=True,
                                     dropout=.3), (vector,), [(3, 1)]),
        (build_regressor, "masked_linear", dict(input_dim=4, activation="sigmoid",
                                                  glorot_init=True), (signal,), [(3, 8, 1)]),
        (build_encoder, "probabilistic_lstm", dict(input_dim=4, seq_len=8, precomputed_features=True),
         (signal, True), [(3, 32), (3, 32), (3, 8, 4)]),
        (build_encoder, "diffusion_lstm", dict(input_dim=4, seq_len=8, precomputed_features=True),
         (signal, True), [(3, 4), (3, 4), (3, 8, 4)]),
        (build_encoder, "feature_sequence_mlp", dict(input_dim=4, feature_dim=9, latent_dim=5),
         (signal,), [(3, 8, 5)] * 2),
        (build_decoder, "variational_mlp", dict(latent_dim=4, output_dim=7, hidden_dims=[5, 6]),
         (signal,), [(3, 8, 7)]),
    ]
    capture.case = "variant"
    for builder, name, options, inputs, shapes in cases:
        capture.check_module(builder, name, options, inputs, shapes, "cpu")


def preset_cases(hidden):
    if hidden:
        for name in sorted(set(available_methods(include_hidden=True)) - set(available_methods())):
            config = load_config(name)
            yield name, "FD001", config, "diffusion_pretraining"
        return
    for method in method_catalog().values():
        for config in method["configurations"].values():
            preset = config["preset"]
            if preset not in (None, "modular"):
                dataset = "NCMAPSS" if preset.startswith("bayesrul_") else "FD001"
                yield preset, dataset, config["default_config"], config["protocol"]


def preset(name, dataset, config, protocol, checkpoints, baseline):
    graph = protocol == "graph_regression"
    t, c = (30, 18) if dataset == "NCMAPSS" else (50 if graph else 30, 14)
    rng = np.random.RandomState(17)

    def split(lengths, ends):
        return ([rng.randn(n, t, c).astype("f") for n in lengths],
                [np.arange(n + end - 1, end - 1, -1, dtype="f") for n, end in zip(lengths, ends)])

    ends = (1, 0, 4, 5) if protocol in ("variational_reconstruction_transfer",
                                      "anchor_pair_refinement") else (1, 0, 1, 0)
    train = split((3, 4) if graph else (10, 11, 12, 13), ends)
    lengths = (2, 3) if graph else (10, 11)
    data = SensorPartitions(train, split(lengths, (1, 0)), split(lengths, (4, 5)), dataset=dataset)
    overrides = {k: 1 for k in ("epochs", "pretrain_epochs", "teacher_epochs") if k in config}
    overrides["batch_size"] = 8
    if graph:
        overrides["graph_batch_size"] = 2
    if dataset == "NCMAPSS":
        overrides["inference"] = {"draws": 2, "predictive_samples": 3}
        if "ensemble" in config:
            overrides["ensemble"] = {"size": 2}
        if "bayesrul" in config and config["bayesrul"].get("posterior"):
            overrides["bayesrul"] = {"posterior": {"pretrain_epochs": 1}}
    run = experiment(name, dataset, partitions=data, overrides=overrides, device="cpu")
    rng_state = torch.get_rng_state()
    initial = state(run.model)
    run.fit()
    torch.manual_seed(654)
    forecast = digest(run.predict())
    result = dict(initial=initial, trained=state(run.model), forecast=forecast,
                  protocol=protocol, dataset=dataset)
    result["history"] = digest(run.history)
    path = checkpoints / (name + ".pt")
    if baseline:
        run.save_checkpoint(path)
    elif path.exists():
        restored = load_model(path, device="cpu", partitions=data)
        torch.manual_seed(654)
        saved = torch.load(str(path), map_location="cpu")
        result["historical_checkpoint"] = all(
            digest(module.state_dict()) == digest(saved["modules"][key])
            for key, module in restored._checkpoint_modules().items())
        result["restored_forecast"] = digest(restored.predict())
    torch.set_rng_state(rng_state)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--presets", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--compare", type=Path, metavar="REFERENCE_JSON")
    args = parser.parse_args()
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=UserWarning)
    if args.presets:
        results = {}
        for name, dataset, config, protocol in preset_cases(args.hidden):
            try:
                results[name] = preset(name, dataset, config, protocol, args.checkpoints, args.baseline)
                print("PASS", name, flush=True)
            except Exception as error:
                results[name] = {"error": str(error), "type": type(error).__name__}
                print("FAIL", name, repr(error), flush=True)
    else:
        capture = Capture()
        capture.checkpoints = args.checkpoints
        capture.write_checkpoints = args.baseline
        capture.results = {}
        capture_components(capture)
        results = capture.results
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    np.savez(str(args.output.with_suffix(".npz")), **_ARRAYS)
    if args.compare is not None:
        comparison = compare_references(args.compare, args.output)
        args.output.with_suffix(".comparison.json").write_text(
            json.dumps(comparison, indent=2, sort_keys=True) + "\n")
        for name, fields in comparison.items():
            if not fields["historical_checkpoint"] or any(
                    result["failures"] for result in fields.values() if isinstance(result, dict)):
                sys.exit("Regression comparison failed for " + name)
    if any("error" in case for case in results.values()):
        sys.exit("At least one preset failed")


if __name__ == "__main__":
    main()

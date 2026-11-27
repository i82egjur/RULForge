"""Bounded FD001 runs against original and repaired repository entry points."""
import argparse
import itertools
import csv
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "reports" / "fd001_runs"
sys.path.insert(0, str(ROOT))
from rulforge.configs import load_config
from rulforge.evaluation import Evaluator
from tools._legacy_metrics import _legacy_distribution, phm2012_metrics, point_metrics
from rulforge.trainers.prediction import predict_batches
from tools._legacy import train_method
from tools.consolidation_results import REPORTS, update
from rulforge.trainers._state import select_device
from rulforge.models._catalog import (
    ACTIVE_GRAPHS as GRAPH, ACTIVE_MODELS,
)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "reports" / ".mpl"))
os.environ.setdefault("RUL_DATASETS_DATA_ROOT", "/home/regea/dataset")

class BenchmarkBlocked(Exception):
    pass


class BoundedLoader:
    def __init__(self, loader, batches):
        self.loader = loader
        self.batches = batches

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        return itertools.islice(self.loader, self.batches)

    def __len__(self):
        return min(len(self.loader), self.batches)


def bound(loader, batches):
    if isinstance(loader, (tuple, list)):
        return tuple(bound(item, batches) for item in loader)
    return BoundedLoader(loader, batches) if loader is not None and batches else loader


def capped_config(config, epochs):
    if not epochs:
        return config
    stage_keys = ("epochs", "pretrain_epochs", "finetune_epochs", "teacher_epochs")
    return dict(config, **{key: min(config[key], epochs) for key in stage_keys if key in config})


def monitor_optimizers(row):
    import torch

    def wrap(original):
        def step(optimizer, *args, **kwargs):
            gradients = [p for group in optimizer.param_groups for p in group["params"]
                         if p.grad is not None]
            if not gradients:
                raise FloatingPointError("Missing optimizer gradients")
            if row["mode"] == "full" and row["gradient_steps"] >= 4 and row["gradient_steps"] % 100:
                row["gradient_steps"] += 1
                return original(optimizer, *args, **kwargs)

            g = torch.cat([p.grad.detach().reshape(-1) for p in gradients])
            if not torch.isfinite(g).all().item():
                raise FloatingPointError("Nonfinite optimizer gradients")
            row["gradient_steps"] += 1
            row["checked_optimizer_steps"] += 1
            row["nonzero_gradient_steps"] += int((g != 0).any().item())
            before = [p.detach().clone() for p in gradients]
            result = original(optimizer, *args, **kwargs)
            after = torch.cat([p.detach().reshape(-1) for p in gradients])
            if not torch.isfinite(after).all().item():
                raise FloatingPointError("Nonfinite parameters after optimizer step")
            row["updated_parameter_steps"] += int(any(not torch.equal(p, old)
                                                       for p, old in zip(gradients, before)))
            return result
        return step

    for optimizer in (torch.optim.Adam, torch.optim.RMSprop):
        optimizer.step = wrap(optimizer.step)


def data_for(train_only_scale=True, window=30, seed=0):
    from rulforge.data.loading import load_data

    root = Path(os.environ["RUL_DATASETS_DATA_ROOT"]) / "CMAPSS"
    required = ["test_FD001.txt", "RUL_FD001.txt"]
    if train_only_scale or window != 30:
        required.append("train_FD001.txt")
    else:
        required.extend(["dev_FD001.txt", "val_FD001.txt",
                         "FD001_scaler_[4, 5, 6, 9, 10, 11, 13, 14, 15, 16, 17, 19, 22, 23].pkl"])
    for filename in required:
        if not (root / filename).is_file():
            raise FileNotFoundError("Existing read-only FD001 input required: " + filename)
    return load_data("FD001", seed, fd001_train_only_scaling=train_only_scale or window != 30,
                     window_size=window)


def graph_run(method, data, args, device, row, feature_extractor):
    import torch
    from tools._legacy import preprocess_data_method
    from rulforge.models._graph import GraphAlgorithm
    from tools._legacy import fit_graph
    from rulforge.configs import graph_direct_config
    from rulforge.architectures.graph_input import graph_feature_config
    from rulforge.trainers.strategies.sampling.gnn_preprocess import graph_loader

    tr_x = data[0]
    if args.graph_preset == "cmapss":
        preset = load_config(method, "FD001")
        config = dict(preset["architecture"])
    else:
        preset = graph_direct_config(method, "BaseDataset", None, 64, 1e-2, None)
        timestamps, sensors = tr_x[0].shape[1:]
        config = {key: (sensors if key in ("num_node", "num_nodes") else timestamps)
                  if value is None else value for key, value in preset["architecture"].items()}
    hp = dict(preset["graph_training"], batch_size=preset["graph_batch_size"],
              learning_rate=preset["lr"])
    settings = {}
    if args.config:
        settings = json.loads(args.config.read_text())
        for name, target in (("training", hp), ("architecture", config)):
            overrides = settings.get(name, {})
            if set(overrides) - set(target):
                raise ValueError("Unknown graph {} settings".format(name))
            target.update(overrides)
        if set(settings) - {"training", "architecture", "architectures", "losses"}:
            raise ValueError("Graph config accepts training, architecture, architectures and losses objects")
    loss_config = load_config(method, overrides={key: settings[key] for key in ("architectures", "losses")
                                                  if key in settings})
    selections = loss_config["architectures"]
    if args.epochs:
        hp["num_epochs"] = min(hp["num_epochs"], args.epochs)
    row["hyperparameters"] = dict(training=hp, architecture=config, architectures=selections, losses=loss_config["losses"])
    row["configuration"] = ("CMAPSS FD001, 50-step windows"
                            if args.graph_preset == "cmapss" else "BaseDataset graph preset")
    train, val, test, scale = preprocess_data_method(*data[:6], method=method)

    tr, va, te = (graph_loader(partition["samples"], partition["labels"], hp["batch_size"])
                  for partition in (train, val, test))
    sensor_adjacency = None
    if args.dataset == "FEMTO1" and method == "STFA":
        from rulforge.data.femto import FEMTO_SENSOR_ADJACENCY
        sensor_adjacency = FEMTO_SENSOR_ADJACENCY
    config = graph_feature_config(method, config, *tr_x[0].shape[1:], feature_extractor,
                                  sensor_adjacency=sensor_adjacency)
    algorithm = GraphAlgorithm(method, config, hp, device, feature_extractor, selections, loss_config).to(device)
    row["hyperparameters"]["architecture"] = config
    started = synchronized_time(device)
    fit_graph(algorithm, bound(tr, args.batches), bound(va, args.batches), device,
              hp["num_epochs"], patience=10)
    row["train_seconds"] = synchronized_time(device) - started
    return algorithm.model, te, scale


def run_one(args, output):
    import numpy as np
    import torch
    from tools._legacy import preprocess_data_method

    row = {"phase": args.phase, "mode": "smoke" if args.epochs else "full", "model": args.model,
           "dataset": args.dataset, "device": args.device, "seed": args.seed, "stage_epochs": args.epochs,
           "batch_cap": args.batches, "gradient_steps": 0, "nonzero_gradient_steps": 0,
           "updated_parameter_steps": 0, "checked_optimizer_steps": 0}
    started = time.monotonic()
    device = select_device(args.device)
    try:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise BenchmarkBlocked("CUDA is unavailable")
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        if args.device.startswith("cuda"):
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        monitor_optimizers(row)
        extractor = None
        point_metric = point_metrics
        if args.dataset == "FEMTO1":
            from rulforge.data.femto import load_femto
            from rulforge.data.features import FeatureExtractor

            extractor = FeatureExtractor().to(device)
            extractor.register_forward_hook(feature_audit(row))
            data = load_femto(test_history=args.model == "similarity",
                              failure_validation=args.model == "gan")
            point_metric = phm2012_metrics
            row["scaler"] = "training_RUL; original acceleration"
        else:
            graph_window = 50 if args.model in GRAPH and args.graph_preset == "cmapss" else 30
            data = data_for(args.train_only_scale, graph_window, args.seed)
            row["scaler"] = "train_only" if args.train_only_scale or graph_window == 50 else "legacy_cache"
        official_targets = np.concatenate(data[5]).astype(np.float64)
        expected_targets = 5 if extractor is not None else 100
        if official_targets.size != expected_targets:
            raise ValueError("Unexpected official test partition size")
        row["raw_input_shape"] = list(data[0][0].shape[1:])

        if args.model in GRAPH:
            row["entry"] = "models.gnn.trainer.fit_graph"
            model, test, scale = graph_run(args.model, data, args, device, row, extractor)
        elif args.model == "similarity":
            row["entry"] = "tools.fd001_audit." + ("run_similarity" if extractor is None else "run_femto_similarity")
            if extractor is None:
                run_similarity(args, row, official_targets, device)
            else:
                run_femto_similarity(args, row, official_targets, device, data, extractor)
            return
        else:
            row["entry"] = "models.models.train_method"
            censor = args.censor
            if censor is None:
                censor = 0.25 if args.model in ("cvae", "cvae_corrected") else 0.
            train_x, train_y = data[:2]
            if censor:
                from rulforge.data.censoring import apply_incremental_censoring
                train_x, train_y, _ = apply_incremental_censoring(train_x, train_y, set(), censor)
            row["censored_fraction"] = censor
            overrides = json.loads(args.config.read_text()) if args.config else {}
            # Older audit invocations wrapped model fields under "config".
            overrides = dict(overrides.pop("config", {}), **overrides)
            config = load_config(args.model, overrides=overrides)
            if args.model == "proposal" and extractor is not None and len(train_x) < 3:
                probe_proposal(train_x, train_y, extractor, device, row)
            train, val, test, scale = preprocess_data_method(
                train_x, train_y, *data[2:6], method=args.model, censored_prop=censor,
                config=config, seed_offset=args.seed)
            row["preprocessing"] = dict(config.get("preprocessing", {}), batch_size=config["batch_size"])
            if isinstance(scale, (tuple, list)):
                scale = scale[0]
            row["configuration"] = "configs/models/{}.json".format(args.model)
            config = capped_config(config, args.epochs)
            training = bound(train, args.batches)
            validation = bound(val, args.batches)
            started_training = time.monotonic()
            model = train_method(training, validation, None, args.model, device=device, scaler_RUL=scale,
                                 config=config, feature_extractor=extractor, random_seed=args.seed)
            row["hyperparameters"] = dict(model.rul_config)
            row["train_seconds"] = synchronized_time(device) - started_training
        if row["nonzero_gradient_steps"] == 0:
            raise RuntimeError("Training entry point returned without a nonzero optimizer gradient")
        if not row["updated_parameter_steps"]:
            raise RuntimeError("No checked optimizer step changed a parameter")
        row["sinkhorn_evaluations"] = getattr(model, "sinkhorn_evaluations", None)
        if args.model == "proposal" and not row["sinkhorn_evaluations"]:
            raise RuntimeError("Proposal training did not evaluate a conditional Sinkhorn term")
        record_parameters(row, model)
        before = synchronized_time(device)
        if args.model == "koopman":
            pred, true, latent = model.predict_RUL(training[0], test, return_representation=True)
            if not np.allclose(true * scale, official_targets, atol=1e-4):
                raise ValueError("Koopman test targets differ from the official partition")
            inputs = dict(y_true=official_targets, y_pred=pred * scale, representations=latent)
        else:
            inputs = predict_batches(args.model, model, test[1] if args.model == "proposal" else test,
                                     float(scale), device, official_targets=official_targets)
        config = dict(row["hyperparameters"], audit_epoch_cap=args.epochs, audit_batch_cap=args.batches)
        Evaluator().evaluate(**inputs, dataset=args.dataset, model_name=args.model,
                             config=config, random_seed=args.seed, output_path=output.with_name("evaluation.json"))
        if "distribution" in inputs:
            row.update(_legacy_distribution(inputs["y_true"], inputs["distribution"], point_metric))
        else:
            row.update(point_metric(inputs["y_true"], inputs["y_pred"]))
        row["eval_seconds"] = synchronized_time(device) - before
        row["test_engines"] = int(official_targets.size)
        if args.save_checkpoint:
            save_checkpoint(model, output.parent, row)
        if extractor is not None and not row.get("feature_calls"):
            raise RuntimeError("Trainer did not call the injected feature extractor")
        row["status"] = "metric_overflow" if "log_nasa_score" in row else "pass"
    except BenchmarkBlocked as error:
        row.update(status="blocked", reason=str(error))
    except (Exception, SystemExit) as error:
        traceback.print_exc()
        row["status"] = "failed"
        row["reason"] = "{}: {}".format(type(error).__name__, error)
    finally:
        row["wall_seconds"] = time.monotonic() - started
        row["peak_cpu_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if args.device.startswith("cuda") and torch.cuda.is_available():
            row["peak_gpu_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        record = json.dumps(row, allow_nan=False)
        with output.open("x") as stream:
            stream.write(record)


def probe_proposal(train_x, train_y, extractor, device, row):
    import torch
    from rulforge.architectures.encoders.ranking import RankingAttentionEncoder
    from rulforge.models.proposal import RankingRUL

    raw = torch.from_numpy(train_x[0][:4]).to(device)
    labels = torch.from_numpy(train_y[0][:4]).to(device) / max(y.max() for y in train_y)
    encoder = RankingAttentionEncoder(raw.shape[2], seq_len=raw.shape[1], feature_extractor=extractor)
    model = RankingRUL(encoder=encoder, emb_dim=encoder.output_size).to(device)
    result = model(raw)
    predictions = result[0] if isinstance(result, tuple) else result
    if predictions.numel() != labels.numel() or not torch.isfinite(predictions).all().item():
        raise FloatingPointError("Invalid proposal supervised probe predictions")
    loss = (predictions.reshape_as(labels) - labels).pow(2).mean()
    loss.backward()
    gradients = [param.grad for param in model.parameters() if param.grad is not None]
    if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
        raise FloatingPointError("Invalid proposal supervised probe gradients")
    row["probe_forward_backward"] = True
    raise BenchmarkBlocked("Conditional transport requires three distinct learning trajectories; FEMTO1 provides two. "
                           "The supervised forward and backward probe passed.")


def feature_audit(row):
    def inspect(extractor, operands, output):
        import torch

        x, = operands
        expected = extractor.output_shape(x.shape[1], x.shape[2])
        if tuple(output.shape) != (x.shape[0], *expected):
            raise ValueError("Incorrect extracted shape")
        if row.get("feature_calls", 0) < 3 and not torch.isfinite(output).all().item():
            raise FloatingPointError("Nonfinite extracted features")
        row["feature_shape"] = list(expected)
        row["feature_calls"] = row.get("feature_calls", 0) + 1
    return inspect


def run_femto_similarity(args, row, official_targets, device, data, extractor):
    from rulforge.trainers.strategies.sampling.preprocessing_similarity import preprocess_windowed_similarity
    from tools._legacy import eval_method

    train, val, partition, _ = preprocess_windowed_similarity(*data[:6], shared_validation_runs=True)
    row["configuration"] = "SMSAE with power health labels, one indicator per acquisition"
    config = capped_config(load_config("similarity"), args.epochs)
    start = synchronized_time(device)
    model = train_method(bound(train, args.batches), bound(val, args.batches), None, "similarity",
                         device=device, config=config, feature_extractor=extractor, random_seed=args.seed)
    record_parameters(row, model)
    if not row["updated_parameter_steps"]:
        raise RuntimeError("No similarity optimizer step changed a parameter")
    row["train_seconds"] = synchronized_time(device) - start
    start = synchronized_time(device)
    report = eval_method("similarity", partition, model, dataset_name="FEMTO1", output_path="evaluation.json")
    row.update({name: result["value"] for name, result in report["metrics"]["deterministic"].items()
                if name in ("rmse", "phm2012_score")})
    row.update(status="pass", test_engines=len(official_targets), eval_seconds=synchronized_time(device) - start)
    if args.save_checkpoint:
        save_checkpoint(model, Path.cwd(), row)


def synchronized_time(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize()
    return time.monotonic()


def record_parameters(row, model):
    parameters = list(model.parameters())
    row["parameters"] = sum(p.numel() for p in parameters)
    row["trainable_parameters"] = sum(p.numel() for p in parameters if p.requires_grad)


def save_checkpoint(model, directory, row):
    import torch
    from rulforge.trainers._state import snapshot_state

    filename = "checkpoint.pt"
    with (directory / filename).open("xb") as stream:
        torch.save(snapshot_state(model), stream)
    row["checkpoint"] = filename


def run_similarity(args, row, official_targets, device):
    import numpy as np
    import pandas as pd
    from rulforge.trainers.similarity import eval_method_similarity, extract_hi_training

    # This benchmark uses the original trajectory-based similarity preprocessor.
    from tools._similarity_data import preprocess_data_similarity
    from rulforge.data.readers.cmapss import CmapssReader

    reader = CmapssReader(fd=1, feature_select=list(range(24)))
    labels = ["unit", "cycle"] + ["feature_{}".format(i) for i in range(24)]
    raw = [pd.DataFrame(np.concatenate(reader._load_features(reader._get_feature_path(split))[0]),
                        columns=labels) for split in ("train", "test")]
    # This detached preprocessor exposes no defaults for the outlier and HI
    # parameters, so the diagnostic is kept separate from paired comparisons.
    row["configuration"] = "diagnostic: z_thresh=3, alpha=2 (unspecified in dispatcher)"
    row["scaler"] = "train_only_similarity_80_20"
    settings = dict(batch_size=32, z_thresh=3., alpha=2., seed=42 + args.seed)
    if args.config:
        overrides = json.loads(args.config.read_text())
        if set(overrides) - {"batch_size", "z_thresh", "alpha", "max_instances", "val_ratio"}:
            raise ValueError("Unsupported similarity configuration")
        settings.update(overrides)
    row["hyperparameters"] = dict(settings)
    train, val, test = preprocess_data_similarity(*raw, **settings)
    config = capped_config(load_config("similarity"), args.epochs)
    start = time.monotonic()
    model = train_method(bound(train, args.batches), bound(val, args.batches), None, "similarity",
                         device=device, config=config, random_seed=args.seed)
    record_parameters(row, model)
    if not row["updated_parameter_steps"]:
        raise RuntimeError("No similarity optimizer step changed a parameter")
    row["train_seconds"] = synchronized_time(device) - start
    before = time.monotonic()
    predictions = np.asarray(eval_method_similarity(test, extract_hi_training(model, train), model=model))
    if predictions.shape != official_targets.shape or not np.isfinite(predictions).all():
        raise ValueError("Similarity RULs must be finite and match official engines")
    row.update(point_metrics(official_targets, predictions))
    Evaluator().evaluate(official_targets, predictions, dataset="FD001", model_name="similarity",
                         config=dict(model.rul_config, audit_preprocessing=settings),
                         random_seed=args.seed, output_path="evaluation.json")
    row.update(status="pass", test_engines=100, eval_seconds=synchronized_time(device) - before)
    if args.save_checkpoint:
        save_checkpoint(model, Path.cwd(), row)


def _preset_argument(value):
    from rulforge.configs._model_names import resolve_method

    try:
        return resolve_method(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def main():
    from rulforge import available_methods

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", help="Run identifier")
    parser.add_argument("--list", action="store_true", help="List benchmark entries")
    parser.add_argument("--model", type=_preset_argument, choices=ACTIVE_MODELS, metavar="METHOD")
    parser.add_argument("--only", nargs="+", type=_preset_argument, choices=ACTIVE_MODELS, metavar="METHOD")
    parser.add_argument("--dataset", choices=("FD001", "FEMTO1"), default="FD001")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("smoke", "full"))
    parser.add_argument("--epochs", type=int, help="Smoke cap per stage. Zero preserves original schedules.")
    parser.add_argument("--batches", type=int, help="Smoke cap per loader. Zero uses all batches.")
    parser.add_argument("--config", type=Path, help="JSON hyperparameter overrides for one model")
    parser.add_argument("--output-dir", type=Path, default=RUNS, help="Run root inside the repository")
    parser.add_argument("--no-status-update", action="store_true", help="Keep existing status and results CSVs intact")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted phase")
    parser.add_argument("--unfinished", action="store_true", help="Select entries without a pass in the status CSV")
    scaling = parser.add_mutually_exclusive_group()
    scaling.add_argument("--train-only-scale", action="store_true", default=True)
    scaling.add_argument("--legacy-scale", action="store_false", dest="train_only_scale")
    parser.add_argument("--censor", type=float)
    parser.add_argument("--graph-preset", choices=("adaptive", "cmapss"), default="cmapss")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=int, help="Wall-clock seconds per model")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    entries = available_methods()
    if args.list:
        for name in entries:
            print(name)
        return
    if not args.phase or Path(args.phase).name != args.phase or args.phase in (".", ".."):
        parser.error("Provide a single-component phase name")
    if args.model and args.only:
        parser.error("Select --model or --only")
    if args.mode == "full" and (args.epochs or args.batches):
        parser.error("Full mode uses the original epoch and batch settings")
    full = args.mode == "full" or args.epochs == 0
    if args.mode == "smoke" and full:
        parser.error("Smoke mode requires a positive epoch cap")
    args.epochs = args.epochs if args.epochs is not None else (0 if full else 1)
    args.batches = args.batches if args.batches is not None else (0 if full else 2)
    args.timeout = args.timeout if args.timeout is not None else (600 if full else 150)
    if min(args.seed, args.epochs, args.batches) < 0 or min(args.threads, args.timeout) <= 0:
        parser.error("Seeds and caps must be nonnegative. Threads and timeout must be positive.")
    if full and args.batches:
        parser.error("An uncapped epoch schedule requires all batches")
    if args.censor is not None and not 0 <= args.censor < 1:
        parser.error("Censoring fraction must be in [0, 1)")
    if args.config:
        args.config = args.config.resolve()
    if args.worker:
        run_one(args, Path.cwd() / "result.json")
        return

    selected = [args.model] if args.model else list(dict.fromkeys(args.only or entries))
    if args.unfinished:
        with (REPORTS / "model_status.csv").open(newline="") as stream:
            passed = {row["model"] for row in csv.DictReader(stream)
                      if row.get(args.dataset.lower() + "_status") == "PASSED"}
        selected = [model for model in selected if model not in passed]
    if args.config and len(selected) != 1:
        parser.error("--config requires a single selected model")
    root = (REPORTS / "femto1_runs" if args.dataset == "FEMTO1" and args.output_dir == RUNS
            else args.output_dir).resolve()
    if root != ROOT and ROOT not in root.parents:
        parser.error("--output-dir must be inside the repository")
    phase_dir = root / args.phase
    if phase_dir.resolve().parent != root:
        parser.error("Phase directory must be inside the selected run root")
    phase_dir.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = phase_dir / "manifest.json"
    keys = ("dataset", "device", "seed", "epochs", "batches", "threads", "graph_preset",
            "censor", "train_only_scale")
    manifest = {key: getattr(args, key) for key in keys}
    manifest["save_checkpoint"] = args.save_checkpoint
    manifest["config"] = json.loads(args.config.read_text()) if args.config else None
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        previous.setdefault("save_checkpoint", False)
        if previous != manifest:
            parser.error("Resume arguments differ from the phase manifest")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for model in selected:
        directory = phase_dir / model
        path = directory / "result.json"
        if args.resume and directory.exists():
            if path.exists():
                try:
                    existing = json.loads(path.read_text())
                except json.JSONDecodeError:
                    existing = {}
                if existing.get("status") in ("pass", "metric_overflow", "blocked"):
                    continue
            attempt = 1
            while (phase_dir / "{}.attempt-{}".format(model, attempt)).exists():
                attempt += 1
            directory.rename(phase_dir / "{}.attempt-{}".format(model, attempt))
        directory.mkdir()
        if not args.no_status_update:
            update(ACTIVE_MODELS, dict(dataset=args.dataset, model=model, status="in_progress",
                                 mode="full" if full else "smoke"))
        command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), args.phase,
                   "--worker", "--model", model]
        for key in keys:
            if key == "train_only_scale":
                command.append("--train-only-scale" if args.train_only_scale else "--legacy-scale")
            elif getattr(args, key) is not None:
                command.extend(("--" + key.replace("_", "-"), str(getattr(args, key))))
        if args.config:
            command.extend(("--config", str(args.config)))
        if args.save_checkpoint:
            command.append("--save-checkpoint")
        before = time.monotonic()
        with (directory / "run.log").open("x") as log:
            try:
                process = subprocess.run(command, cwd=str(directory), stdout=log, stderr=subprocess.STDOUT,
                                         timeout=args.timeout, env=dict(os.environ, MPLBACKEND="Agg", TMPDIR=str(directory)))
                reason = "Subprocess exited with status {}".format(process.returncode)
            except subprocess.TimeoutExpired:
                reason = "Subprocess exceeded {} s".format(args.timeout)
        if not path.exists():
            with path.open("x") as stream:
                json.dump(dict(phase=args.phase, model=model, device=args.device, dataset=args.dataset,
                               seed=args.seed, mode="full" if full else "smoke",
                               stage_epochs=args.epochs, batch_cap=args.batches, status="failed",
                               reason=reason, wall_seconds=time.monotonic() - before), stream)
        try:
            row = json.loads(path.read_text())
        except json.JSONDecodeError:
            row = {"status": "failed", "reason": "Unreadable run record; see run.log"}
        if not args.no_status_update:
            update(ACTIVE_MODELS, dict(row, dataset=args.dataset, model=model, evidence=str(path.relative_to(ROOT))))
        print(model, row["status"], row.get("reason", row.get("rmse")), flush=True)


if __name__ == "__main__":
    main()

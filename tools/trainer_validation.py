"""Run capped trainer regression checks on the official FD001 or FEMTO1 partition."""
import hashlib
import json
import os
import random
import sys
import traceback
from pathlib import Path
sys.path.insert(0, os.environ.get("RUL_VALIDATION_SOURCE", str(Path(__file__).resolve().parents[1])))

import numpy as np
import torch
from rulforge import available_methods, experiment, load_model
from rulforge.configs import load_config
from rulforge.configs._model_names import resolve_method
from rulforge.models._catalog import ACTIVE_GRAPHS
from tools._legacy import train_method
from rulforge.data.censoring import apply_incremental_censoring
from tools._legacy import preprocess_data_method
from rulforge.data.femto import FEMTO_SENSOR_ADJACENCY, load_femto
from tools._legacy import eval_method
from rulforge.data.features import FeatureExtractor
from tools.fd001_audit import bound, capped_config, data_for, monitor_optimizers


def main():
    dataset, output, mode = sys.argv[1:4]
    requested = tuple(map(resolve_method, sys.argv[4:])) or available_methods()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    trace = os.environ.get("RUL_VALIDATION_TRACE") == "1"
    torch.set_num_threads(1)
    if dataset == "FD001":
        data = data_for(True, 30)
        graph_data = data_for(True, 50)
    else:
        data = graph_data = load_femto()
    for name in requested:
        target = output / (name + ".json")
        if target.exists():
            continue
        row = dict(model=name, dataset=dataset, stage_history=[], gradients=[],
                   gradient_steps=0, nonzero_gradient_steps=0, updated_parameter_steps=0,
                   checked_optimizer_steps=0)
        originals = torch.optim.Adam.step, torch.optim.RMSprop.step
        trace_arrays = {}
        print(dataset, mode, name, flush=True)
        try:
            torch.manual_seed(0)
            np.random.seed(0)
            from rulforge.models._graph import fix_randomness
            fix_randomness(0)
            torch.optim.Adam.step, torch.optim.RMSprop.step = originals
            row["mode"] = "smoke"
            monitor_optimizers(row)
            def trace_step(update):
                def step(optimizer, *args, **kwargs):
                    digest = hashlib.sha256()
                    gradients = []
                    for group in optimizer.param_groups:
                        for parameter in group["params"]:
                            if parameter.grad is not None:
                                values = parameter.grad.detach().cpu().numpy()
                                digest.update(values.tobytes())
                                if trace:
                                    gradients.append(values.reshape(-1))
                    if trace and gradients:
                        trace_arrays["gradient_{}".format(len(row["gradients"]))] = np.concatenate(gradients)
                    row["gradients"].append(digest.hexdigest())
                    return update(optimizer, *args, **kwargs)
                return step
            torch.optim.Adam.step, torch.optim.RMSprop.step = map(trace_step, (torch.optim.Adam.step, torch.optim.RMSprop.step))
            use = graph_data if name in ACTIVE_GRAPHS else data
            censor = .25 if name in {"cvae", "cvae_corrected", "gan"} else 0.
            if dataset == "FEMTO1" and name == "similarity":
                use = load_femto(test_history=True)
            train_x, train_y = use[:2]
            if censor:
                train_x, train_y, _ = apply_incremental_censoring(train_x, train_y, set(), censor)
            extractor = FeatureExtractor() if dataset == "FEMTO1" else None
            if extractor is not None:
                row["feature_calls"] = 0
                def feature_hook(module, inputs, outputs):
                    row["feature_calls"] += 1
                extractor.register_forward_hook(feature_hook)
            config = load_config(name, dataset if name in ACTIVE_GRAPHS and dataset == "FD001" else None)
            if name in ACTIVE_GRAPHS:
                config["graph_training"]["num_epochs"] = 1
                config["graph_batch_size"] = 4
                if dataset == "FEMTO1" and name == "STFA":
                    config["sensor_adjacency"] = FEMTO_SENSOR_ADJACENCY
            if name == "gan":
                config["objective"]["lambda_generated"] = .1
            config = capped_config(config, 1)
            if os.environ.get("RUL_EXERCISE_UNFREEZING") == "1":
                if "unfreeze_epoch" in config:
                    config["unfreeze_epoch"] = 0
                if name == "proposal" and mode != "legacy":
                    config["training"]["unfreeze"] = dict.fromkeys(config["training"]["unfreeze"], 1)
            if name not in {"proposal", "temporal_loss"}:
                config["batch_size"] = 4
            if mode == "legacy":
                tr, va, te, scale = preprocess_data_method(train_x, train_y, *use[2:6], method=name,
                        censored_prop=censor, config=config, validation_labels_known=dataset == "FEMTO1")
                if name not in ACTIVE_GRAPHS:
                    tr, va = bound(tr, 2), bound(va, 2)
                else:
                    for part in (tr, va):
                        for key in ("samples", "labels"):
                            part[key] = part[key][:8]
                model = train_method(tr, va, te, name, scaler_RUL=scale, config=config, feature_extractor=extractor,
                                     random_seed=0, dataset=dataset if name in ACTIVE_GRAPHS and dataset == "FD001" else None)
                torch.manual_seed(100)
                result = eval_method(name, te, model, tr, scale, dataset, metrics=["rmse"])
            else:
                from rulforge.models._assembly import make_trainer
                from rulforge.trainers.strategies.sampling import build_sampling
                from rulforge.data.partitions import SensorPartitions

                partitions = SensorPartitions((train_x, train_y), tuple(use[2:4]), tuple(use[4:6]),
                                              dataset, censor, dataset == "FEMTO1")
                sampler = build_sampling(config["training"]["sampling"], config, partitions)
                def sampling(data):
                    batches = sampler(data)
                    if name not in ACTIVE_GRAPHS:
                        batches.train = bound(batches.train, 2)
                        batches.validation = bound(batches.validation, 2)
                    else:
                        for part in (batches.train, batches.validation):
                            for key in ("samples", "labels"):
                                part[key] = part[key][:8]
                    return batches
                if mode == "public":
                    torch_state, numpy_state, random_state = (
                        torch.get_rng_state(), np.random.get_state(), random.getstate())
                    default = experiment(name, dataset, partitions=partitions, device="cpu")
                    row["default_parameters"] = sum(p.numel() for p in default.model.parameters())
                    del default
                    torch.set_rng_state(torch_state)
                    np.random.set_state(numpy_state)
                    random.setstate(random_state)
                    trainer = experiment(name, dataset, overrides=config, partitions=partitions,
                                         device="cpu", feature_extractor=extractor, sampling=sampling)
                else:
                    trainer = make_trainer(name, config, partitions, "cpu", extractor, 0, dataset, sampling=sampling)
                row["initial_parameters"] = sum(p.numel() for p in trainer.model.parameters())
                if os.environ.get("RUL_EXERCISE_UNFREEZING") == "1":
                    trainer.pretrain()
                    model = trainer.fine_tune()
                else:
                    model = trainer.fit()
                torch.manual_seed(100)
                original_prediction = trainer.predict()
                checkpoint = output / "checkpoint.pt"
                trainer.save_checkpoint(checkpoint)
                before = {key:value.clone() for key,value in model.state_dict().items()}
                with torch.no_grad():
                    next(model.parameters()).add_(1)
                if mode == "public":
                    trainer = load_model(checkpoint, device="cpu", partitions=partitions,
                                         feature_extractor=extractor, sampling=sampling)
                    model = trainer.model
                else:
                    trainer.load_checkpoint(checkpoint)
                checkpoint.unlink()
                assert all(torch.equal(before[key], value) for key,value in model.state_dict().items())
                row["checkpoint"] = True
                row["stage_history"] = trainer.history
                row["frozen_parameters"] = [key for key, param in model.named_parameters() if not param.requires_grad]
                if os.environ.get("RUL_EXERCISE_UNFREEZING") == "1":
                    if name == "proposal":
                        for module in config["training"]["unfreeze"]:
                            assert all(p.requires_grad for p in getattr(model.encoder, module).parameters())
                        assert not model.encoder.norm.weight.requires_grad
                    else:
                        assert all(param.requires_grad for param in model.encoder.parameters())
                with torch.no_grad():
                    torch.manual_seed(100)
                    pred = trainer.predict()
                    for key in ("y_true", "y_pred", "representations"):
                        if pred.get(key) is not None:
                            np.testing.assert_allclose(pred[key], original_prediction[key], rtol=2e-4, atol=2e-6)
                    for key, value in pred.get("distribution", {}).items():
                        if isinstance(value, np.ndarray):
                            np.testing.assert_allclose(value, original_prediction["distribution"][key],
                                                       rtol=2e-4, atol=2e-6)
                    torch.manual_seed(100)
                    latent = trainer.encode()
                if latent is None:
                    assert pred.get("representations") is None
                else:
                    np.testing.assert_allclose(pred["representations"], latent, rtol=2e-4, atol=2e-6)
                row["representation"] = None if latent is None else list(latent.shape)
                row["targets"] = int(len(pred["y_true"]))
                arrays = [pred[key] for key in ("y_true", "y_pred", "representations")
                          if pred.get(key) is not None]
                arrays.extend(value for value in pred.get("distribution", {}).values()
                              if isinstance(value, np.ndarray))
                row["prediction_hash"] = hashlib.sha256(
                    b"".join(np.asarray(value).tobytes() for value in arrays)).hexdigest()
                if trace:
                    trace_arrays.update(("prediction_{}".format(i), value) for i, value in enumerate(arrays))
                torch.manual_seed(100)
                result = trainer.evaluate(metrics=["rmse", "crps", "kruskal_stress"],
                                          output_path=output / (name + ".evaluation.json"))
                with (output / (name + ".evaluation.json")).open() as stream:
                    assert json.load(stream) == result
            row["rmse"] = result["metrics"]["deterministic"]["rmse"]["value"]
            row["parameters"] = sum(p.numel() for p in model.parameters())
            row["status"] = "PASS"
            assert row["updated_parameter_steps"] > 0 and row["rmse"] is not None
            if extractor is not None:
                assert row["feature_calls"] > 0
            digest = hashlib.sha256()
            for value in model.state_dict().values():
                digest.update(value.detach().cpu().numpy().tobytes())
            row["weights"] = digest.hexdigest()
        except Exception as error:
            traceback.print_exc()
            status = "BLOCKED" if type(error).__name__ == "InsufficientTrainingTrajectories" else "FAIL"
            row.update(status=status, reason="{}: {}".format(type(error).__name__, error))
        finally:
            torch.optim.Adam.step, torch.optim.RMSprop.step = originals
            if trace and row["status"] == "PASS":
                np.savez(str(target.with_suffix(".npz")), **trace_arrays)
            target.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

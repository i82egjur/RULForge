"""Compatibility adapters for historical benchmark scripts."""
import torch

from benchmarks.datasets.configuration import load_config
from rulforge.configs import apply_overrides
from rulforge.evaluation import Evaluator
from rulforge.methods._prediction import label_scale
from tools._benchmark import prediction_inputs
from rulforge.methods.direct_regression.validation import point_validation_score


def train_method(train_loader, val_loader, test_loader, method,
                 scaler_RUL=None, device=torch.device("cpu"), comb=None,
                 batch_size=None, early_stopping=None, lr=None, config=None,
                 load_architecture=False, feature_extractor=None, dataset=None,
                 random_seed=None):
    """Fit on training and validation and attach the resolved run configuration."""
    supplied, feature_extractor = resolve_training_options(
        method, dataset, config, batch_size, early_stopping, lr, comb, feature_extractor, random_seed)

    from tools._benchmark import make_trainer
    from rulforge.data.sampling import LoaderPartitions

    data = LoaderPartitions(train_loader, val_loader, test_loader, scaler_RUL)
    trainer = make_trainer(method, supplied, data, device, feature_extractor, random_seed, dataset)
    return trainer.model if load_architecture else trainer.fit()



def resolve_training_options(method, dataset=None, config=None, batch_size=None, early_stopping=None,
                             lr=None, comb=None, feature_extractor=None, random_seed=None):
    from rulforge.data.features import FeatureExtractor

    supplied = load_config(method, dataset, config)
    overrides = {key: value for key, value in (
        ("batch_size", batch_size), ("early_stopping", early_stopping),
        ("lr", lr), ("comb", comb)) if value is not None}
    profile = supplied["training"]
    if profile["sampling"] == "graph" and batch_size is not None:
        overrides["graph_batch_size"] = batch_size
    if profile["builder"] == "contrastive_anchor" and lr is not None:
        overrides["regression_lr"] = lr
    if profile["builder"] == "contrastive_views" and early_stopping is not None:
        overrides["pretrain_patience"] = early_stopping
    if isinstance(feature_extractor, dict):
        overrides["feature_extractor"] = feature_extractor
    if profile["sampling"] == "graph" and random_seed is not None:
        overrides["graph_seed"] = random_seed
    supplied = apply_overrides(supplied, overrides)
    if isinstance(feature_extractor, dict) or (feature_extractor is None and supplied["feature_extraction_enabled"]):
        feature_extractor = FeatureExtractor(**supplied["feature_extractor"])

    return supplied, feature_extractor


def preprocess_data_method(x_train, y_train, x_val, y_val, x_test, y_test,
                           method, censored_prop=None, batch_size=None, early_stopping=10,
                           validation_labels_known=False, seed_offset=0, dataset=None, config=None):
    from rulforge.data.partitions import SensorPartitions
    from rulforge.data.sampling import build_sampling

    resolved = load_config(method, dataset, config)
    data = SensorPartitions((x_train, y_train), (x_val, y_val), (x_test, y_test),
                            dataset, validation_labels_known=validation_labels_known)
    from benchmarks.datasets.censoring import simulated_variational_censoring

    proportion = 0.99 if censored_prop is None else censored_prop
    data = simulated_variational_censoring(data, method, proportion, resolved.get("preprocessing", {}).get("seed", 42) + seed_offset)
    strategy = build_sampling(resolved["training"]["sampling"], resolved, data, batch_size, seed_offset)
    result = strategy(data)
    return result.train, result.validation, result.test, result.scale


def eval_method(method, test_loader, model, train_loader=None, scaler_RUL=None,
                dataset_name=None, val=False, save=False, crps=False, device=None,
                metrics=None, output_path=None, evaluation_parameters=None, random_seed=None,
                return_report=True, trajectory_ids=None, timestamps=None, censored=None):
    """Evaluate a supplied partition using its native RUL scaling."""

    scale = label_scale(scaler_RUL)
    config = getattr(model, "rul_config", None)
    if random_seed is None:
        random_seed = getattr(model, "rul_seed", None)
    device = torch.device(device) if device is not None else next(model.parameters()).device

    def evaluate(y_true, y_pred=None, **inputs):
        report = Evaluator().evaluate(
            y_true, y_pred, dataset=dataset_name, model_name=method,
            partition="validation" if val else "test", random_seed=random_seed, config=config,
            metrics=metrics, output_path=output_path,
            evaluation_parameters=evaluation_parameters, trajectory_ids=trajectory_ids,
            timestamps=timestamps, censored=censored, **inputs)
        if return_report or output_path is not None:
            return report
        return {name: value["value"] for group in report["metrics"].values()
                for name, value in group.items() if value["status"] == "ok"}
    return evaluate(**prediction_inputs(method, test_loader, model, train_loader, scale, device, val))


def fit_supervised(model, train_loader, validate, batch_loss, optimizer, device, epochs,
                   patience, scheduler=None, max_grad_norm=None, skip_singletons=False):
    """Compatibility entry for callers that supply an assembled optimizer."""
    from rulforge.methods._experiment import BaseTrainer
    from rulforge.core.training.stage import Stage
    from rulforge.components.representation_learning.fine_tuning import Joint
    from rulforge.components.generic.training.standard import Standard
    from rulforge.data.sampling import LoaderPartitions

    joint = Joint()
    strategy = Standard(lambda _: optimizer, lambda _: scheduler, max_grad_norm, skip_singletons)
    objective = lambda candidate, batch: batch_loss(candidate, *batch)
    trainer = BaseTrainer(model=model, regression_loss=batch_loss,
                                fine_tuning_strategy=joint, hyperparameters={"epochs": epochs},
                                data=LoaderPartitions(train_loader, None, None), optimization_strategy=strategy,
                                device=device)
    return trainer._run((Stage("regression", model, train_loader, epochs, objective, strategy,
                               joint, validate, patience),))


def fit_graph(algorithm, train_loader, val_loader, device, epochs, patience):
    def validate(candidate):
        return point_validation_score(candidate.model, val_loader, 1., device,
                                      criterion=candidate.validation)

    return fit_supervised(algorithm, train_loader, validate, lambda model, x, y: model.loss(x, y),
                          algorithm.optimizer, device, epochs, patience)

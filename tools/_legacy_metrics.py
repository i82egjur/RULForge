"""Compatibility adapters for historical audit tools."""
import numpy as np

from rulforge.evaluation import Evaluator
from rulforge.inference.prediction import predict_batches


def _flat(report, names):
    return {name: data["value"] if data["status"] == "ok" else None
            for group in report["metrics"].values() for name, data in group.items() if name in names}


def point_metrics(y, p):
    names = ["rmse", "nasa_score", "log_nasa_score"]
    report = Evaluator().evaluate(y, p, dataset={"protocol": "nasa"}, metrics=names)
    result = _flat(report, names)
    if result["nasa_score"] is not None:
        del result["log_nasa_score"]
    return result


def phm2012_metrics(y, p):
    if (np.asarray(y) <= 0).any():
        raise ValueError("PHM2012 scoring requires positive actual RULs")
    names = ["rmse", "phm2012_score"]
    return _flat(Evaluator().evaluate(y, p, dataset={"protocol": "phm2012"}, metrics=names), names)


def _legacy_distribution(y, prediction, point_metric):
    names = ["rmse", "nasa_score", "log_nasa_score", "phm2012_score", "crps", "picp", "mpiw", "min_predictive_std"]
    protocol = "phm2012" if point_metric is phm2012_metrics else "nasa"
    evaluator = Evaluator()
    result = _flat(evaluator.evaluate(y, distribution=prediction, dataset={"protocol": protocol},
                                      metrics=names, evaluation_parameters={"confidence": 0.95}), names)
    if result["nasa_score"] is not None or protocol != "nasa":
        del result["log_nasa_score"]
    del result["phm2012_score" if protocol == "nasa" else "nasa_score"]
    names90 = ["picp", "mpiw", "nmpiw"]
    report90 = evaluator.evaluate(y, distribution=prediction, metrics=names90)
    result.update((name + "_90", value) for name, value in _flat(report90, names90).items())
    return result


def distribution_metrics(y, samples=None, mean=None, std=None, mixture=None, point_metric=point_metrics):
    if samples is not None:
        prediction = dict(kind="samples", samples=samples)
    elif mixture is not None:
        prediction = dict(kind="gaussian_mixture", loc=mixture[0], scale=mixture[1])
    else:
        prediction = dict(kind="gaussian", mean=mean, std=std)
    return _legacy_distribution(y, prediction, point_metric)


def evaluate_batches(method, model, loader, scale, device, official_targets=None, point_metric=point_metrics):
    inputs = predict_batches(method, model, loader, scale, device, official_targets)
    if "distribution" in inputs:
        return _legacy_distribution(inputs["y_true"], inputs["distribution"], point_metric)
    return point_metric(inputs["y_true"], inputs["y_pred"])

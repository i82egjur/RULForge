"""Validate predictive inputs and run registered RUL metrics."""
from collections.abc import Mapping
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from .metrics.deterministic import DeterministicMetrics as D
from rulforge.core._numerics import trapezoid
from rulforge.components.generic.losses.squared_error import mean_squared_residual
from rulforge.components.generic.inference.distributions import gaussian_moments

from .metrics.probabilistic import ProbabilisticMetrics as P
from .metrics.representation import RepresentationMetrics as R, temporal_reference_stress
from .metric import Metric


DET, PROB, REP = "deterministic", "probabilistic", "representation"


DEFAULT_PARAMETERS = dict(confidence=0.90, gaussian_approximation=False,
                          calibration_bins=100, calibration_type="interval", pair_mode="all", nonmetric=False, eps=1e-12,
                          max_pairs=40000, n_neighbors=5, n_triplets=100000,
                          min_ttf_margin=0.25, prediction_tolerance=1e-12, rep_seed=0)
FORMATS = {
    "gaussian": {"mean", "std"},
    "gaussian_mixture": {"loc", "scale"},
    "samples": {"samples"},
    "quantiles": {"levels", "quantiles"},
    "interval": {"lower", "upper", "confidence"},
}


class Evaluator:
    """Validate RUL forecasts and calculate registered metrics by metric family."""
    @staticmethod
    def available_metrics():
        """List the metric names accepted by the evaluator.

        Returns
        -------
        tuple of str
            Supported metric names in registry order.
        """
        return tuple(REGISTRY)

    def evaluate(self, y_true, y_pred=None, distribution=None, representations=None,
                 trajectory_ids=None, timestamps=None, dataset=None, metrics=None,
                 output_path=None, evaluation_parameters=None, model_name=None,
                 partition=None, random_seed=None, config=None, censored=None, auxiliary=None,
                 uncertainty=None, predictive_samples=None, evaluation_times=None):
        """Score aligned RUL or survival forecasts and report metric applicability.

        Parameters
        ----------
        y_true : array-like
            Observed RUL of shape (observations,) or (observations, 1), in dataset
            units.
        y_pred : array-like or None
            Point forecasts aligned with y_true and in the same units. An available
            predictive mean takes precedence. Default is ``None``.
        distribution : mapping, SurvivalDistribution or None
            Distribution parameters or a fitted residual survival forecast in target units.
            Default is ``None``.
        representations : array-like or None
            Floating latent vectors of shape (observations, latent_features).
            Default is ``None``.
        trajectory_ids : array-like or None
            One trajectory ID for each observation. Required for intra- and
            inter-trajectory comparisons. Default is ``None``.
        timestamps : array-like or None
            One time per observation for representation metrics. None uses target
            RUL. Default is ``None``.
        dataset : str, mapping or None
            Dataset name or metadata with an explicit scoring protocol.
        metrics : sequence of str or None
            Metric names. None selects every metric. Default is ``None``.
        output_path : str or path-like or None
            Filesystem path for the operation. Default is ``None``.
        evaluation_parameters : mapping or None
            Optional evaluation registry settings. Default is ``None``.
        model_name : str or None
            Method name used for dispatch or report metadata, as applicable.
            Default is ``None``.
        partition : str or None
            Report split name. None uses the dataset metadata or defaults to
            'test'. Default is ``None``.
        random_seed : int or None
            Experiment seed recorded in the report. Default is ``None``.
        config : mapping or None
            Resolved configuration containing the options for this operation.
            Default is ``None``.
        censored : array-like or None
            Boolean mask of shape (observations,). True excludes a row from
            representation metrics. Default is ``None``.

        auxiliary : mapping or None
            Named binary outcomes with aligned y_true labels and y_pred
            probabilities. Each outcome is scored separately from RUL.

        uncertainty : mapping or None
            Optional Gaussian decomposition with a population or sample
            variance convention. The report recomputes summary moments from
            the supplied conditional distributions.
        predictive_samples : array-like or None
            Optional Gaussian mixture draws (draws, observations). The
            report records their count and scores the requested distribution.

        evaluation_times : array-like or None
            Optional grid for survival integrated Brier scores. None selects
            a grid within observed validation and training support.

        Returns
        -------
        dict
            Report with value, status and reason per metric, grouped by metric
            family.
        """
        started = time.monotonic()
        if isinstance(metrics, str):
            raise ValueError("metrics must be a sequence of metric names")
        requested = list(REGISTRY if metrics is None else metrics)
        if any(not isinstance(name, str) for name in requested):
            raise ValueError("metrics must contain names")
        requested = list(dict.fromkeys(requested))
        unknown = [name for name in requested if name not in REGISTRY]
        if unknown:
            raise ValueError("Unknown metrics: {}".format(unknown))
        settings = Evaluator._settings(evaluation_parameters)
        info = Evaluator._dataset_info(dataset, partition)
        target = Evaluator._array(y_true, "y_true", 1)
        from rulforge.components.survival.distributions.residual import SurvivalDistribution

        if isinstance(distribution, SurvivalDistribution):
            if uncertainty is not None or predictive_samples is not None:
                raise ValueError("Survival forecasts already specify their predictive distribution")
            report = self._evaluate_survival(
                target, y_pred, distribution, representations, trajectory_ids, timestamps, dataset,
                requested, settings, model_name, partition, random_seed, config, censored,
                auxiliary, evaluation_times, started)
            Evaluator._write_report(report, output_path)
            return report
        if evaluation_times is not None:
            raise ValueError("evaluation_times requires a survival distribution")
        n = len(target)
        point = None if y_pred is None else Evaluator._array(y_pred, "y_pred", 1, n)
        prediction, mean = Evaluator._distribution(distribution, n)
        original_kind = prediction["kind"] if prediction is not None else None
        decomposition = None
        if uncertainty is not None:
            if original_kind not in ("gaussian", "gaussian_mixture"):
                raise ValueError("Uncertainty decomposition requires conditional Gaussian predictions")
            convention = uncertainty["variance_convention"]
            loc, scale = ((prediction["loc"], prediction["scale"]) if original_kind == "gaussian_mixture"
                          else (prediction["mean"][None], prediction["std"][None]))
            moments = gaussian_moments(loc, scale, convention)
            decomposition = dict(components=len(loc), variance_convention=convention)
            for key in ("aleatoric_variance", "epistemic_variance", "total_variance"):
                decomposition["mean_" + key] = float(np.mean(moments[key]))
        if original_kind == "gaussian_mixture" and settings["gaussian_approximation"]:
            if decomposition is None:
                moments = gaussian_moments(prediction["loc"], prediction["scale"])
            prediction = dict(kind="gaussian", mean=moments["mean"], std=moments["std"])
        if predictive_samples is not None:
            predictive_samples = Evaluator._array(predictive_samples, "predictive_samples", 2)
            if predictive_samples.shape[1] != n:
                raise ValueError("Predictive samples must align with the targets")
        if mean is not None:
            point = mean
        labels = target if timestamps is None else Evaluator._array(timestamps, "timestamps", 1, n)
        ids = None if trajectory_ids is None else Evaluator._array(trajectory_ids, "trajectory_ids", 1, n, dtype=None)
        if ids is not None and (ids.dtype.kind not in "biufUS" or (ids.dtype.kind in "f" and not np.isfinite(ids).all())):
            raise ValueError("trajectory_ids must be finite numbers or strings")
        z = None if representations is None else Evaluator._array(representations, "representations", 2)
        if z is not None and len(z) != n:
            raise ValueError("representations must have one row per target")
        if censored is not None:
            mask = Evaluator._array(censored, "censored", 1, n, dtype=None)
            if mask.dtype == np.uint8 and hasattr(censored, "detach") and (mask <= 1).all():
                # PyTorch 1.0 represents masks using ByteTensor.
                mask = mask.astype(bool)
            if mask.dtype.kind != "b":
                raise ValueError("censored must be boolean")
            labels = labels[~mask]
            z = None if z is None else z[~mask]
            ids = None if ids is None else ids[~mask]

        interval = None
        interval_issue = ("missing_input", "No predictive distribution")
        if prediction is not None and any("interval" in REGISTRY[name].inputs for name in requested):
            with np.errstate(over="ignore", invalid="ignore"):
                interval = P.interval(prediction, settings["confidence"])
            if interval is None:
                interval_issue = ("not_applicable", "Prediction does not cover the requested interval level")
            elif not np.isfinite(interval).all() or (interval[0] > interval[1]).any():
                interval = None
                interval_issue = ("error", "Prediction interval calculation produced nonfinite bounds")
        with np.errstate(over="ignore", invalid="ignore"):
            residual = None if point is None else point - target
        ctx = dict(settings, target=target, residual=residual, prediction=prediction,
                   interval=interval, z=z, labels=labels, ids=ids, protocol=info["protocol"], survival=None)
        groups = dict((group, {}) for group in (REP, DET, PROB))
        missing = {"survival": ("not_applicable", "Requires a survival distribution"),
                   "z": ("missing_input", "No latent representations"),
                   "interval": interval_issue,
                   "residual": ("missing_input", "No point prediction or predictive mean"),
                   "prediction": ("missing_input", "No predictive distribution")}
        for name in requested:
            metric = REGISTRY[name]
            issue = Evaluator._protocol(metric.protocol)(ctx) if metric.protocol else None
            issue = issue or next((missing[key] for key in metric.inputs if key in missing and ctx[key] is None), None)
            if not issue and metric.availability:
                issue = metric.availability(ctx)
            value = float("nan")
            if not issue:
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                        value = float(metric.function(*(ctx[key] for key in metric.inputs)))
                except FloatingPointError as error:
                    issue = ("error", str(error))
                if not issue and not np.isfinite(value):
                    status = "not_applicable" if metric.group == REP and np.isnan(value) else "error"
                    issue = (status, "Degenerate or nonfinite metric calculation")
                    value = float("nan")
            status, reason = issue or ("ok", None)
            groups[metric.group][name] = dict(value=value, status=status, reason=reason)
        report = dict(schema_version=1, model_name=model_name, dataset=Evaluator.native(info), partition=info["partition"],
                      random_seed=Evaluator.native(random_seed), config=Evaluator.native(config), metrics=groups, sample_count=n,
                      evaluation_seconds=time.monotonic() - started, evaluation_parameters=settings)
        if prediction is not None and (decomposition is not None or settings["gaussian_approximation"]):
            report["predictive_distribution"] = dict(input_kind=original_kind, scored_kind=prediction["kind"])
        if decomposition is not None:
            report["uncertainty"] = decomposition
        if predictive_samples is not None:
            report["predictive_sample_count"] = len(predictive_samples)
        if auxiliary is not None:
            report["auxiliary"] = Evaluator._binary_auxiliary(auxiliary, n)
        Evaluator._write_report(report, output_path)
        return report

    def _evaluate_survival(self, target, point, distribution, representations, trajectory_ids,
                           timestamps, dataset, requested, settings, model_name, partition,
                           random_seed, config, censored, auxiliary, evaluation_times, started):
        from .metrics.survival import survival_metrics

        n = len(target)
        if len(distribution) != n or (target < 0).any():
            raise ValueError("Supply aligned nonnegative survival durations")
        mask = (np.zeros(n, dtype=bool) if censored is None else
                Evaluator._array(censored, "censored", 1, n, dtype=None))
        if mask.dtype == np.uint8 and hasattr(censored, "detach") and (mask <= 1).all():
            mask = mask.astype(bool)
        if mask.dtype.kind != "b":
            raise ValueError("censored must be boolean")
        event = ~mask
        ids = None if trajectory_ids is None else Evaluator._array(trajectory_ids, "trajectory_ids", 1, n, dtype=None)
        times = None if timestamps is None else Evaluator._array(timestamps, "timestamps", 1, n)
        point = distribution.point() if point is None else Evaluator._array(point, "y_pred", 1, n, dtype=None)
        z = None if representations is None else Evaluator._array(representations, "representations", 2)
        if z is not None and len(z) != n:
            raise ValueError("representations must have one row per target")
        base = [name for name in requested if REGISTRY[name].group in (DET, REP)]
        if event.any():
            observed_point = point[event] if np.isfinite(point[event]).all() else None
            report = self.evaluate(
                target[event], observed_point, representations=None if z is None else z[event],
                trajectory_ids=None if ids is None else ids[event], dataset=dataset, metrics=base,
                evaluation_parameters=settings, model_name=model_name, partition=partition,
                random_seed=random_seed, config=config)
        else:
            report = self.evaluate(target, dataset=dataset, metrics=[], evaluation_parameters=settings,
                                   model_name=model_name, partition=partition, random_seed=random_seed, config=config)
            for name in base:
                report["metrics"][REGISTRY[name].group][name] = dict(
                    value=float("nan"), status="not_applicable", reason="No observed failures")
        metrics, support = survival_metrics(distribution, target, event, set(requested), settings["confidence"],
                                            ids, times, evaluation_times)
        for name in requested:
            if name in base:
                continue
            report["metrics"][PROB][name] = metrics.get(name, dict(
                value=float("nan"), status="not_applicable", reason="Metric is undefined for this survival format"))
        if auxiliary is not None:
            report["auxiliary"] = Evaluator._binary_auxiliary(auxiliary, n)
        report.update(sample_count=n, predictive_distribution=support, evaluation_seconds=time.monotonic() - started)
        return report

    @staticmethod
    def _protocol(name):
        return lambda ctx: ("not_applicable", "Requires the {} protocol".format(name)) if ctx["protocol"] != name else None

    @staticmethod
    def _kinds(*kinds):
        def check(ctx):
            if ctx["prediction"]["kind"] not in kinds:
                return "not_applicable", "Requires one of these predictive formats: " + ", ".join(kinds)
        check.prediction_kinds = kinds
        return check

    @staticmethod
    def _bayesrul_nll(ctx):
        prediction = ctx["prediction"]
        if prediction["kind"] == "gaussian_mixture" and len(prediction["loc"]) == 1:
            return None
        return _GAUSSIAN_ONLY(ctx)

    @staticmethod
    def _crps(ctx):
        issue = _CRPS_KINDS(ctx)
        if issue:
            return issue
        prediction = ctx["prediction"]
        if prediction["kind"] == "quantiles" and (prediction["levels"][0] != 0 or prediction["levels"][-1] != 1):
            return "not_applicable", "Quantile CRPS requires endpoints at probabilities zero and one"

    @staticmethod
    def _phm(ctx):
        if (ctx["target"] <= 0).any():
            return "not_applicable", "PHM2012 requires positive target RULs"

    @staticmethod
    def _log_nasa(ctx):
        if not ctx["residual"].any():
            return "not_applicable", "NASA score is zero"

    @staticmethod
    def _positive_spread(ctx):
        if ctx["target"].max() == ctx["target"].min():
            return "not_applicable", "Target RUL range is zero"

    @staticmethod
    def _representation(ctx, neighbors=False):
        if ctx["pair_mode"] != "all" and ctx["ids"] is None:
            return "missing_input", "Trajectory identifiers are required for intra/inter comparisons"
        if len(ctx["labels"]) < 2:
            return "not_applicable", "At least two uncensored representations are required"
        if neighbors:
            counts = ([len(ctx["labels"])] if ctx["pair_mode"] == "all" else
                      list(np.unique(ctx["ids"], return_counts=True)[1]))
            if ctx["pair_mode"] == "inter":
                return "not_applicable", "Trustworthiness supports all samples or within-trajectory neighborhoods"
            if not any(2 * ctx["n_neighbors"] < count for count in counts):
                return "not_applicable", "Trustworthiness requires k < n/2"

    @staticmethod
    def _trust(z, labels, ids, pair_mode, n_neighbors):
        if pair_mode == "all":
            return R.trustworthiness(z, labels, n_neighbors)
        values, counts = [], []
        for group in np.unique(ids):
            mask = ids == group
            if mask.sum() > 2 * n_neighbors:
                values.append(R.trustworthiness(z[mask], labels[mask], n_neighbors))
                counts.append(mask.sum())
        return np.average(values, weights=counts)

    @staticmethod
    def _triplet(z, labels, ids, pair_mode, n_triplets, min_ttf_margin, prediction_tolerance, rep_seed):
        return R.triplet_accuracy(z, labels, ids, pair_mode, n_triplets, min_ttf_margin,
                                  prediction_tolerance, rep_seed)["accuracy"]

    @staticmethod
    def native(value):
        """Convert tensors, arrays and nonfinite floats to JSON-compatible values.

        Parameters
        ----------
        value : object
            Tensor, array, scalar or nested container to convert for JSON.

        Returns
        -------
        object
            Recursively converted value, replacing nonfinite floating values with
            None.
        """
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return Evaluator.native(value.tolist())
        if isinstance(value, np.generic):
            return Evaluator.native(value.item())
        if isinstance(value, Mapping):
            return {key: Evaluator.native(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Evaluator.native(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    @staticmethod
    def _array(value, name, ndim, n=None, dtype=np.float64):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        data = np.asarray(value, dtype=dtype)
        if ndim == 1 and data.ndim == 2 and data.shape[1] == 1:
            data = data[:, 0]
        if data.ndim != ndim or not data.size or (n is not None and data.shape[-1] != n):
            raise ValueError("Invalid shape for {}".format(name))
        if dtype is not None and not np.isfinite(data).all():
            raise ValueError("{} must be finite".format(name))
        return data

    @staticmethod
    def _confidence(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
            raise ValueError("confidence must be a number strictly between zero and one")
        return value

    @staticmethod
    def _distribution(data, n):
        if data is None:
            return None, None
        if not isinstance(data, Mapping) or not isinstance(data.get("kind"), str) or data["kind"] not in FORMATS:
            raise ValueError("distribution requires a supported kind")
        kind = data["kind"]
        fields = FORMATS[kind]
        if fields - set(data) or set(data) - fields - {"kind", "mean"}:
            raise ValueError("Invalid fields for {} predictions".format(kind))
        prediction = {"kind": kind}
        matrices = {"samples", "loc", "scale", "quantiles"}
        for key in fields | ({"mean"} & set(data)):
            if key == "confidence":
                prediction[key] = Evaluator._confidence(data[key])
            else:
                prediction[key] = Evaluator._array(data[key], key, 2 if key in matrices else 1, None if key == "levels" else n)
        mean = prediction.get("mean")
        if kind == "gaussian" and (prediction["std"] <= 0).any():
            raise ValueError("Gaussian predictions require positive scales")
        if kind == "gaussian_mixture":
            if prediction["loc"].shape != prediction["scale"].shape or (prediction["scale"] <= 0).any():
                raise ValueError("Mixture requires matching locations and positive scales")
            loc = prediction["loc"]
            mean = (loc / len(loc)).sum(axis=0)
        if kind == "samples":
            samples = prediction["samples"]
            mean = (samples / len(samples)).sum(axis=0)
        if kind == "interval" and (prediction["lower"] > prediction["upper"]).any():
            raise ValueError("Prediction interval bounds are reversed")
        if kind == "quantiles":
            levels, values = prediction["levels"], prediction["quantiles"]
            if len(levels) != len(values) or len(levels) < 2 or levels[0] < 0 or levels[-1] > 1 or (
                np.diff(levels) <= 0).any() or (np.diff(values, axis=0) < 0).any():
                raise ValueError("Quantiles require increasing levels and noncrossing values")
            if mean is None and levels[0] == 0 and levels[-1] == 1:
                mean = trapezoid(values, x=levels, axis=0)
        return prediction, mean

    @staticmethod
    def _settings(parameters):
        settings = dict(DEFAULT_PARAMETERS)
        if parameters is not None and not isinstance(parameters, Mapping):
            raise TypeError("evaluation_parameters must be a mapping")
        for key, val in (parameters or {}).items():
            if key not in settings:
                raise ValueError("Unknown evaluation parameter: " + key)
            default = settings[key]
            if val is None and key == "max_pairs":
                pass
            elif isinstance(default, float):
                if type(val) not in (int, float) or not np.isfinite(val) or val < 0:
                    raise ValueError("Invalid evaluation parameter: " + key)
            elif type(val) is not type(default) or (type(val) is int and val < (0 if key == "rep_seed" else 1)):
                raise ValueError("Invalid evaluation parameter: " + key)
            settings[key] = val
        Evaluator._confidence(settings["confidence"])
        if settings["calibration_bins"] < 2 or settings["calibration_type"] not in ("interval", "quantile"):
            raise ValueError("Calibration requires at least two bins and a valid calibration type")
        if settings["pair_mode"] not in ("all", "intra", "inter"):
            raise ValueError("Invalid pair_mode")
        return settings

    @staticmethod
    def _dataset_info(dataset, partition):
        if dataset is not None and not isinstance(dataset, (str, Mapping)):
            raise TypeError("dataset must be a name or mapping")
        info = dict(dataset) if isinstance(dataset, Mapping) else {"name": dataset}
        name = info.get("name")
        if name is not None and not isinstance(name, str):
            raise TypeError("Dataset name must be a string")
        partition = partition or info.get("partition") or "test"
        protocol = info.get("protocol")
        if protocol not in (None, "nasa", "phm2012"):
            raise ValueError("Unknown dataset protocol")
        return dict(info, protocol=protocol, partition=partition)

    @staticmethod
    def _binary_auxiliary(auxiliary, observations):
        if not isinstance(auxiliary, Mapping):
            raise TypeError("auxiliary must map event names to binary targets and probabilities")
        results = {}
        for name, event in auxiliary.items():
            if not isinstance(name, str) or not name or not isinstance(event, Mapping):
                raise ValueError("Each auxiliary event needs a name and a target/probability mapping")
            target = Evaluator._array(event.get("y_true"), name + " targets", 1, observations)
            p = Evaluator._array(event.get("y_pred"), name + " probabilities", 1, observations)
            if not np.isin(target, (0, 1)).all() or ((p < 0) | (p > 1)).any():
                raise ValueError("Expected binary labels and probabilities in [0, 1] for " + name)
            scores = {"accuracy": np.mean(target == (p >= 0.5)),
                      "brier_score": mean_squared_residual(p - target)}
            results[name] = dict(sample_count=observations, positive_count=int(target.sum()),
                                 metrics={metric: dict(value=float(value), status="ok", reason=None)
                                          for metric, value in scores.items()})
        return results

    @staticmethod
    def _write_report(report, output_path):
        if output_path is not None:
            payload = json.dumps(Evaluator.native(report), allow_nan=False, indent=2) + "\n"
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(payload)
                    stream.close()
                    os.link(str(temporary), str(path))
                finally:
                    temporary.unlink()

    @staticmethod
    def evaluate_predictions(y_true, y_pred=None, *, metrics=None, output_path=None, **inputs):
        """Score all or selected metrics and return a JSON-ready report.

        Parameters
        ----------
        y_true : array-like
            Observed RUL of shape (observations,) or (observations, 1), in dataset
            units.
        y_pred : array-like or None
            Point forecasts aligned with y_true and in the same units. An available
            predictive mean takes precedence. Default is ``None``.
        metrics : sequence of str or None
            Metric names. None selects every metric. Default is ``None``.
        output_path : str or path-like or None
            Destination for strict JSON. The file must not exist. Default is
            ``None``.
        **inputs : dict
            Additional inputs forwarded to Evaluator.evaluate.

        Returns
        -------
        dict
            JSON-ready report with None for unavailable metric values.

        Raises
        ------
        ValueError
            A metric, input shape, distribution or setting is invalid.
        FileExistsError
            The strict JSON report destination already exists.

        Examples
        --------
        >>> from rulforge import evaluate_predictions
        >>> report = evaluate_predictions([10, 25], [11, 23], metrics=["rmse"])
        >>> round(report["metrics"]["deterministic"]["rmse"]["value"], 3)
        1.581

        See Also
        --------
        rulforge.evaluation.evaluator.Evaluator.evaluate
        """
        return Evaluator.native(Evaluator().evaluate(y_true, y_pred, metrics=metrics, output_path=output_path, **inputs))


_GAUSSIAN_ONLY = Evaluator._kinds("gaussian")


_CRPS_KINDS = Evaluator._kinds("gaussian", "samples", "quantiles", "gaussian_mixture")


Evaluator._bayesrul_nll.prediction_kinds = _GAUSSIAN_ONLY.prediction_kinds + ("one-component gaussian_mixture",)


Evaluator._crps.prediction_kinds = _CRPS_KINDS.prediction_kinds


REGISTRY = {
    "rmse": Metric(DET, D.rmse, ("residual",)),
    "mse": Metric(DET, D.mse, ("residual",)),
    "mae": Metric(DET, D.mae, ("residual",)),
    "nasa_tolerance_accuracy": Metric(DET, D.nasa_tolerance_accuracy, ("residual",), protocol="nasa"),
    "nasa_score": Metric(DET, D.nasa_score, ("residual",), protocol="nasa"),
    "log_nasa_score": Metric(DET, D.log_nasa_score, ("residual",), Evaluator._log_nasa, "nasa"),
    "phm2012_score": Metric(DET, D.phm2012_score, ("residual", "target"), Evaluator._phm, "phm2012"),
    "rmsce": Metric(PROB, P.rmsce, ("target", "prediction", "calibration_bins", "calibration_type"),
                    Evaluator._kinds("gaussian", "gaussian_mixture")),
    "sharpness": Metric(PROB, P.sharpness, ("prediction",), Evaluator._kinds("gaussian", "samples", "gaussian_mixture")),
    "bayesrul_nll": Metric(PROB, P.bayesrul_nll, ("target", "prediction"), Evaluator._bayesrul_nll),
    "survival_concordance": Metric(PROB, None, ("survival",)),
    "integrated_brier_score": Metric(PROB, None, ("survival",)),
    "crps": Metric(PROB, P.crps, ("target", "prediction"), Evaluator._crps),
    "nll": Metric(PROB, P.nll, ("target", "prediction"), Evaluator._kinds("gaussian", "gaussian_mixture")),
    "picp": Metric(PROB, P.picp, ("target", "interval")),
    "mpiw": Metric(PROB, P.mpiw, ("interval",)),
    "nmpiw": Metric(PROB, P.nmpiw, ("target", "interval"), Evaluator._positive_spread),
    "reliability_score": Metric(PROB, P.reliability_score, ("target", "interval", "confidence")),
    "min_predictive_std": Metric(PROB, P.min_predictive_std, ("prediction",), Evaluator._kinds("gaussian", "samples", "gaussian_mixture")),
    "kruskal_stress": Metric(REP, R.kruskal_stress,
                             ("z", "labels", "ids", "pair_mode", "nonmetric", "eps", "max_pairs", "rep_seed"), Evaluator._representation),
    "temporal_reference_stress": Metric(REP, temporal_reference_stress,
                                        ("z", "labels", "ids", "pair_mode", "eps", "max_pairs", "rep_seed"), Evaluator._representation),
    "concordance_index": Metric(REP, R.concordance_index,
                                ("z", "labels", "ids", "pair_mode", "max_pairs", "rep_seed"), Evaluator._representation),
    "trustworthiness": Metric(REP, Evaluator._trust, ("z", "labels", "ids", "pair_mode", "n_neighbors"),
                              lambda ctx: Evaluator._representation(ctx, neighbors=True)),
    "triplet_accuracy": Metric(REP, Evaluator._triplet, ("z", "labels", "ids", "pair_mode", "n_triplets",
                                               "min_ttf_margin", "prediction_tolerance", "rep_seed"), Evaluator._representation),
}


native = Evaluator.native
_write_report = Evaluator._write_report

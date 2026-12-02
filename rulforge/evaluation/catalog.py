"""Metadata derived from the unified evaluator's execution registry."""
from .evaluator import DEFAULT_PARAMETERS, FORMATS, REGISTRY


_AGGREGATION = {
    "rmse": "Root of mean squared error across observations",
    "mse": "Mean squared error across observations",
    "mae": "Mean absolute error across observations",
    "nasa_tolerance_accuracy": "Fraction within inclusive NASA tolerance",
    "nasa_score": "Sum of asymmetric exponentiated residual penalties",
    "log_nasa_score": "Natural log of the summed NASA score",
    "phm2012_score": "Mean asymmetric percentage-error score",
    "rmsce": "Root mean square coverage error over calibration levels",
    "sharpness": "Root mean predictive variance over observations",
    "bayesrul_nll": "Mean BayesRUL Gaussian NLL convention",
    "crps": "Mean per-observation CRPS. Quantiles require levels 0 and 1.",
    "nll": "Mean negative log predictive density",
    "picp": "Fraction of observations inside their interval",
    "mpiw": "Mean prediction interval width",
    "nmpiw": "Mean interval width divided by the positive observed RUL range",
    "reliability_score": "Absolute difference between coverage and requested confidence",
    "min_predictive_std": "Minimum predictive standard deviation over observations",
    "kruskal_stress": "Normalized stress over eligible pairs after fitting reference distances",
    "temporal_reference_stress": "Normalized stress over eligible pairs against temporal distances",
    "survival_concordance": "Strict time-to-event pairs with half credit for tied risk",
    "integrated_brier_score": "Time-averaged IPCW survival Brier score",
    "concordance_index": "Fraction of comparable pairs ordered consistently, with half credit for ties",
    "trustworthiness": "Neighbour-rank trustworthiness. Within-run scores are weighted by eligible run size.",
    "triplet_accuracy": "Fraction of sampled eligible triplets ordered correctly",
}


class MetricCatalog:
    @staticmethod
    def metric_catalog():
        """Describe the input requirements and aggregation for each evaluator entry."""
        result = {}
        for name, metric in REGISTRY.items():
            keys = metric.inputs
            representation = "z" in keys
            distribution = getattr(metric.availability, "prediction_kinds", ())
            parameters = {key: DEFAULT_PARAMETERS[key] for key in keys if key in DEFAULT_PARAMETERS}
            if "survival" in keys:
                distribution = ("survival",)
            if "interval" in keys:
                distribution = tuple(FORMATS)
                parameters["confidence"] = DEFAULT_PARAMETERS["confidence"]
            prediction = ("Point forecast or available predictive mean" if "residual" in keys else
                          "Central prediction interval" if "interval" in keys else
                          "Predictive distribution" if "prediction" in keys or "survival" in keys else None)
            target = ("Aligned RUL or timestamps for distances. Censored rows are excluded." if representation else
                      "Observed RUL" if "residual" in keys or "target" in keys else
                      "Evaluator requires aligned y_true for row alignment")
            if "survival" in keys:
                target = "Observed follow-up and right-censoring indicator"
            if name == "phm2012_score":
                target = "Strictly positive observed RUL"
            metadata = ("Trajectory IDs for intra/inter pairing with optional timestamps and censoring mask"
                        if representation else None)
            if name == "trustworthiness":
                metadata = "Optional timestamps and censoring mask. Use trajectory IDs for within-run neighbourhoods."
            result[name] = dict(id=name, group=metric.group, inputs=keys, prediction=prediction,
                                target=target, dataset_protocol=metric.protocol,
                                trajectory_metadata=metadata,
                                distribution=distribution,
                                representations="(observations, latent_features)" if representation else None,
                                aggregation=_AGGREGATION[name],
                                parameters=parameters)
        return result


metric_catalog = MetricCatalog.metric_catalog

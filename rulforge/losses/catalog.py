"""Input contracts and stage placements for registered objectives."""
from inspect import isclass, signature

from . import _REGISTRY


# Placement describes objectives that can occur in either part of a plan,
# including joint objectives and auxiliary regularizers.
_CONTRACTS = {
    "point": ("Matching scalar or structured point tensors", "Point target or observed sensor signal",
              "Target can be a paired gap or a teacher output when the plan supplies it",
              ("pretraining", "regression"), "Elementwise error reduced over all elements"),
    "gaussian": ("Gaussian location and positive standard deviation", "Observed RUL",
                 None, ("regression",), "Mean, sum or unreduced elementwise scores"),
    "samples": ("Empirical predicted draws with leading draw axis", "Observed RUL",
                None, ("regression",), "Score the draws per observation, then aggregate"),
    "multitask": ("Point RUL and binary failure probability", "Observed RUL and derived failure labels",
                  "Failure indicator", ("regression",), "Scalar RUL squared error with weighted binary error"),
    "evidential": ("Normal-inverse-gamma parameters", "Observed RUL",
                   "Predictive evidence parameters", ("regression",), "Batch mean of NLL and evidence penalty"),
    "rgcnu": ("Point RUL and log variance", "Observed RUL", "Log variance",
              ("regression",), "Mean Gaussian location-scale term mixed with summed dispersion penalty"),
    "gap": ("Changes between paired scores", "Relative temporal gaps",
            "Pair alignment and margin", ("pretraining",), "Mean absolute discrepancy above the margin"),
    "censored": ("Point discriminator outputs", "Observed neighbour RUL and censoring time",
                 "Scale, feature pairs, flags and optional generated features", ("regression",),
                 "Weighted sum of independently reduced observed, censored and matching terms"),
    "ranking": ("Ordered tuplet scores", "Relative time and observed RUL for applicable transport terms",
                "Tuplet indices and optional reference/transport data", ("pretraining",),
                "Weighted scalar combination of ranking and optional distribution terms"),
    "transport": ("Point clouds of scores", "Label information supplied by the calling plan",
                  "Reference cloud", ("pretraining",), "Debiased scalar Sinkhorn transport cost"),
    "supcr": ("Two embedding batches", "Continuous targets determine relative distances",
              "Correspondence between views", ("pretraining",), "Mean contrastive log loss over eligible pairs"),
    "temporal_pair": ("Two latent batches", "Paired temporal displacement",
                      "Aligned paired latent batches", ("pretraining",), "Scalar empirical CRPS of displacement"),
    "diffusion": ("Latent location and positive diffusion", "Relative time gaps",
                  "Pair indices and latent width", ("pretraining",),
                  "Mean analytical CRPS with projected displacement variance penalty"),
    "variational": ("Point reconstruction or RUL with Gaussian latent parameters", "Sensor signal or observed RUL",
                    "Latent mean and log variance", ("pretraining", "regression"),
                    "Mean squared error plus weighted Gaussian KL"),
    "weight_elbo": ("Mean conditional NLL and weight KL", "Observed RUL for conditional NLL",
                    "Training-set size, weight KL and optional input-element normalization", ("regression",),
                    "Scalar NLL plus training-set-normalized KL"),
    "posterior": ("Gaussian location and positive standard deviation", "Observed RUL",
                  "Weight posterior KL", ("regression",), "Configured reduction of Gaussian NLL plus weighted KL"),
    "sequence": ("Sequential Gaussian model output mapping", "Observed RUL or reconstruction input according to branch",
                 "Sequential prior and posterior moments", ("pretraining", "regression"),
                 "Sum over feature axes, then mean over batch and time for NLL and KL"),
    "sampled_kl": ("Empirical latent draws", "No labels", "Draw axis for estimated moments",
                   ("pretraining", "regression"), "Sum over latent channels, mean over observations"),
    "scale_kl": ("Gaussian latent location and scale", "No labels", "Standard normal prior",
                 ("pretraining", "regression"), "Sum over latent channels, mean over observations"),
    "graph": ("Node features and adjacency", "No labels for the penalty", "Graph adjacency",
              ("regression",), "Mean adjacency-weighted squared distance plus adjacency norm penalty"),
    "pool": ("Log prior and pooling scores", "No labels for the penalty", "Graph pooling probabilities",
             ("regression",), "KL with configurable reduction and a batchmean default"),
    "ewc": ("Named model parameters", "Labels used to estimate Fisher in the plan",
            "Fisher diagonal, reference parameters and runtime weight", ("regression",),
            "Half the weighted sum of Fisher-scaled squared deviations"),
    "siamese": ("Paired point predictions", "Observed endpoint RULs and relative gap",
                "Paired outputs and temporal gap", ("regression",), "Mean point MAE terms with weighted gap MAE"),
    "similarity": ("Sensor reconstruction and health sequence", "Sensor signal and health indicator targets",
                   "Optional validity mask", ("pretraining", "regression"), "Weighted combination of two masked mean squared errors"),
    "koopman": ("Predicted observable vector", "Future observed encoder output",
                "Aligned paired window and operator projection", ("pretraining", "regression"), "Mean squared Euclidean error"),
    "rbm": ("Positive and negative scalar phase statistics", "No labels", "RBM phases and sampled hidden/visible states",
            ("pretraining",), "Negative phase statistic minus positive phase statistic"),
    "domain": ("Domain logits", "Binary domain targets", "Domain discriminator output",
               ("pretraining",), "Elementwise BCE with logits and configurable reduction"),
}

_REDUCTIONS = {
    "rmse": "Square root of mean squared error plus epsilon inside the root",
    "norm_rmse": "L2 norm divided by the square root of the number of elements",
    "sampled_rmse": "RMSE of the empirical predictive mean",
    "empirical_crps": "Empirical CRPS per observation with mean, sum or no reduction",
    "mse": "Squared error with mean, sum or no reduction",
    "mae": "Absolute error with mean, sum or no reduction",
    "smooth_l1": "Piecewise quadratic/linear error with mean, sum or no reduction",
}


def objective_names(category):
    """Return objective identifiers applicable to the requested stage category."""
    return tuple(sorted(name for name, (group, _, _) in _REGISTRY.items()
                        if category in _CONTRACTS[group][3]))


def objective_catalog(category):
    """Describe the selected objectives using their actual callable signatures."""
    result = {}
    for name in objective_names(category):
        group, factory, options = _REGISTRY[name]
        prediction, labels, auxiliary, stages, reduction = _CONTRACTS[group]
        operands = signature(factory.forward if isclass(factory) else factory).parameters
        result[name] = dict(
            id=name, implementation=factory.__module__ + "." + factory.__name__, group=group,
            operands=tuple(key for key in operands if key != "self" and key not in options),
            prediction=prediction, labels=labels, auxiliary=auxiliary, stages=stages,
            parameters=tuple(options), signature=str(signature(factory)),
            reduction=_REDUCTIONS.get(name, reduction))
    return result

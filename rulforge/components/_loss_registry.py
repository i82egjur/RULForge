"""Registry for the RUL optimization objectives."""

import inspect
import math
from collections.abc import Mapping
from functools import partial
from torch import nn
from rulforge.components.representation_learning.generative.losses.evidential import evidential_nll
from rulforge.components.representation_learning.generative.losses.censored_adversarial import gan_censored
from rulforge.components.representation_learning.metric_learning.losses.contrastive import supcr_loss
from rulforge.components.generic.losses.crps import empirical_crps
from rulforge.components.generic.losses.crps import gaussian_crps
from rulforge.components.generic.losses.nll import gaussian_nll
from rulforge.components.generic.losses.mae import MAELoss
from rulforge.components.generic.losses.squared_error import SquaredErrorLoss
from rulforge.components.generic.losses.smooth_l1 import SmoothL1Loss
from rulforge.components.representation_learning.metric_learning.losses.regularization import ewc_penalty
from rulforge.components.direct_regression.losses.graph import graph_smoothness
from rulforge.components.representation_learning.metric_learning.losses.dynamics import koopman_consistency
from rulforge.components.representation_learning.generative.losses.energy import rbm_contrastive_divergence
from rulforge.components.representation_learning.metric_learning.losses.paired import siamese_mae
from rulforge.components.similarity.losses.reconstruction import similarity_reconstruction
from rulforge.components.representation_learning.metric_learning.losses.temporal import TemporalDisplacementCRPSLoss
from rulforge.components.direct_regression.losses.variational import bayesian_gaussian, negative_weight_elbo
from rulforge.components.representation_learning.generative.losses.sequential import sequential_elbo
from rulforge.components.generic.losses.variational import variational_mse
from rulforge.components.direct_regression.losses.graph import pooling_kl
from rulforge.components.generic.losses.gaussian import sampled_kl, standard_kl_scale
from rulforge.components.survival.losses.discrete import (
    binary_survival_nll,
    deephit_ranking,
    discrete_nll,
    piecewise_nll,
)
from rulforge.components.survival.losses.cox import cox_cc_nll, cox_ph_nll, cox_time_nll
from rulforge.components.survival.losses.weibull import weibull_nll


# Each entry declares the inputs the trainer must supply and the allowed options.
# Criteria in one group accept the same positional inputs.
_GROUPS = {
    "survival": {
        "weibull_nll": (weibull_nll, "step"),
        "cox_ph_nll": (cox_ph_nll, ""),
        "cox_cc_nll": (cox_cc_nll, ""),
        "cox_time_nll": (cox_time_nll, ""),
        "deephit_ranking": (deephit_ranking, "sigma block"),
        "discrete_nll": (discrete_nll, ""),
        "binary_survival_nll": (binary_survival_nll, ""),
        "piecewise_nll": (piecewise_nll, ""),
    },
    "evidential": {"evidential_nll": (evidential_nll, "regularization eps")},
    "censored": {"gan_censored": (gan_censored, "failure_weight censor_weight matching_weight generated_weight epsilon")},
    "point": {
        "mse": (SquaredErrorLoss, "reduction"),
        "mae": (MAELoss, "reduction"),
        "smooth_l1": (SmoothL1Loss, "beta reduction"),
        "rmse": (SquaredErrorLoss, "epsilon", {"root": True}),
        "norm_rmse": (SquaredErrorLoss, "", {"norm": True}),
    },
    "gaussian": {
        "gaussian_nll": (gaussian_nll, "reduction min_scale full"),
        "gaussian_crps": (gaussian_crps, "reduction min_scale"),
    },
    "samples": {
        "empirical_crps": (empirical_crps, "fair reduction"),
        "sampled_rmse": (SquaredErrorLoss, "epsilon", {"sampled": True, "epsilon": 1e-8}),
    },
    "supcr": {"supcr": (supcr_loss, "tau normalize squared")},
    "diffusion": {"temporal_displacement_crps": (TemporalDisplacementCRPSLoss, "latent_dim eps lambda_reg")},
    "variational": {"variational_mse": (variational_mse, "kl_weight kl_dim")},
    "weight_elbo": {"negative_weight_elbo": (negative_weight_elbo, "dataset_size input_elements")},
    "posterior": {"bayesian_gaussian": (bayesian_gaussian, "kl_weight reduction")},
    "sequence": {"sequential_elbo": (sequential_elbo, "kl_weight")},
    "sampled_kl": {"sampled_kl": (sampled_kl, "epsilon")},
    "scale_kl": {"standard_kl_scale": (standard_kl_scale, "")},
    "graph": {"graph_smoothness": (graph_smoothness, "gamma")},
    "pool": {"kl_div": (pooling_kl, "reduction")},
    "ewc": {"ewc": (ewc_penalty, "")},
    "siamese": {"siamese_mae": (siamese_mae, "weight")},
    "similarity": {"similarity_reconstruction": (similarity_reconstruction, "reconstruction_weight supervision_weight")},
    "koopman": {"koopman_consistency": (koopman_consistency, "")},
    "rbm": {"rbm_contrastive_divergence": (rbm_contrastive_divergence, "")},
    "domain": {"bce_logits": (nn.BCEWithLogitsLoss, "reduction")},
}


_REGISTRY = {
    name: (group, factory, options.split(), defaults[0] if defaults else {})
    for group, entries in _GROUPS.items()
    for name, (factory, options, *defaults) in entries.items()
}


class LossRegistry:
    @staticmethod
    def available_losses():
        """Return the supported names in alphabetical order.

        Returns
        -------
        tuple of str
            Registered loss names in alphabetical order.
        """
        return tuple(sorted(_REGISTRY))

    @staticmethod
    def _factory(name, options):
        if not isinstance(name, str) or name not in _REGISTRY:
            raise ValueError("Unknown loss: {!r}".format(name))
        _, factory, supported, _ = _REGISTRY[name]
        for key, value in options.items():
            if key not in supported:
                raise ValueError("Unsupported {} hyperparameter: {}".format(name, key))
            if key == "reduction":
                reductions = ("mean", "sum", "none")
                if name == "kl_div":
                    reductions += ("batchmean",)
                valid = value in reductions
            elif key == "weights":
                valid = (isinstance(value, (list, tuple)) and len(value) == 3
                         and all(type(w) in (float, int) and math.isfinite(w) and w >= 0 for w in value))
            elif key in ("normalize", "squared", "fair", "full"):
                valid = type(value) is bool
            elif key == "kl_dim":
                valid = type(value) is int and value in (-1, 1)
            elif key in ("latent_dim", "num_points", "min_points", "dataset_size", "input_elements", "block"):
                valid = type(value) is int and value > 0
            else:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
                if key in ("tau", "eps", "blur", "sigma", "step") or (key == "epsilon" and name in ("sampled_kl", "gan_censored")):
                    valid = valid and value > 0
            if not valid:
                raise ValueError("Invalid {} hyperparameter {}: {!r}".format(name, key, value))
        if inspect.isclass(factory):
            inspect.signature(factory).bind(**options)
        return factory

    @staticmethod
    def build_loss(name, **hyperparameters):
        """Return a fresh native module, custom module, or configured function.

        Parameters
        ----------
        name : str
            Registered component name.
        **hyperparameters : mapping
            Named options for the selected component or resolved training
            configuration.

        Returns
        -------
        callable
            Fresh loss module or configured function.
        """
        factory = LossRegistry._factory(name, hyperparameters)
        if inspect.isclass(factory):
            return factory(**dict(_REGISTRY[name][3], **hyperparameters))
        return partial(factory, **hyperparameters)

    @staticmethod
    def loss_selection(value):
        """Normalize and validate a registered loss specification.

        Parameters
        ----------
        value : str or mapping
            Registry name or a mapping with name and optional hyperparameters.

        Returns
        -------
        dict
            Registered loss name and any configured hyperparameters.
        """
        if isinstance(value, str):
            return {"name": value}
        if (not isinstance(value, Mapping) or set(value) - {"name", "hyperparameters"}
                or not isinstance(value.get("name"), str)
                or not isinstance(value.get("hyperparameters", {}), Mapping)):
            raise ValueError("Loss selection requires a name and optional hyperparameters")
        return dict(value)

    @staticmethod
    def stage_group(name):
        """Get the compatibility group for a registered loss.

        Parameters
        ----------
        name : str
            Registered component name.

        Returns
        -------
        str
            Loss compatibility group used when changing stage objectives.
        """
        if name not in _REGISTRY:
            raise ValueError("Unknown loss: " + name)
        return _REGISTRY[name][0]

    @staticmethod
    def stage_options(config, stage, **context):
        """Resolve loss options from configuration and runtime context.

        Parameters
        ----------
        config : mapping
            Resolved configuration containing the options for this operation.
        stage : str
            Name of the training stage or loss slot.
        **context : dict
            Keyword options passed through to the component or operation.

        Returns
        -------
        tuple
            Loss name and resolved hyperparameters.
        """
        spec = config["losses"][stage]
        options = {}
        for key, value in spec.get("hyperparameters", {}).items():
            if isinstance(value, str) and value.startswith("$"):
                value = config
                for part in spec["hyperparameters"][key][1:].split("."):
                    if not isinstance(value, Mapping) or part not in value:
                        raise ValueError("Unknown configuration reference in losses.{}.{}".format(stage, key))
                    value = value[part]
            options[key] = value
        if set(options) & set(context):
            raise ValueError("Runtime loss dimensions are inferred from model inputs")
        options.update(context)
        # Training and checkpoint selection consume scalars.
        if options.get("reduction") == "none":
            raise ValueError("Expected scalar reduction at losses." + stage)
        return spec["name"], options

    @staticmethod
    def stage_loss(config, stage, device=None, **context):
        """Construct the configured objective for one training slot.

        Parameters
        ----------
        config : mapping
            Resolved configuration containing the options for this operation.
        stage : str
            Name of the training stage or loss slot.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU. Default is ``None``.
        **context : dict
            Keyword options passed through to the component or operation.

        Returns
        -------
        callable or None
            Configured loss for the slot, or None for an absent slot.
        """
        name, options = LossRegistry.stage_options(config, stage, **context)
        objective = LossRegistry.build_loss(name, **options)
        return objective.to(device) if device is not None and isinstance(objective, nn.Module) else objective

    @staticmethod
    def validate_stages(config):
        """Check loss compatibility with the configured training profile.

        Parameters
        ----------
        config : mapping
            Resolved configuration containing the options for this operation.
        """
        for stage, spec in config["losses"].items():
            context = {"latent_dim": 1} if LossRegistry.stage_group(spec["name"]) == "diffusion" else {}
            name, options = LossRegistry.stage_options(config, stage, **context)
            LossRegistry._factory(name, options)


available_losses = LossRegistry.available_losses
build_loss = LossRegistry.build_loss
loss_selection = LossRegistry.loss_selection
stage_group = LossRegistry.stage_group
stage_options = LossRegistry.stage_options
stage_loss = LossRegistry.stage_loss
validate_stages = LossRegistry.validate_stages

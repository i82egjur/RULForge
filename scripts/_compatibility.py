"""Join configured consumers and exercised injection contracts for docs and audits."""

from collections import defaultdict

from rulforge.components._reuse import reuse_metadata
from scripts._composition_evidence import REPLACEMENT_EXAMPLES

# Components wired directly in Python and therefore absent from the slot registry.
NATIVE = {
    "conditional_gaussian_regression": {
        "GaussianRUL": "architecture internals", "Standard": "optimization policy",
    },
    "weight_posterior_regression": {"WeightPosterior": "Bayesian affine layers"},
    "supervised_distillation": {"DistillationRegressor": "student network"},
    "conditioned_dynamics_reconstruction": {
        "ConditionedOperator": "latent dynamics", "LeastSquaresReadout": "latent readout",
    },
    "variational_latent_dynamics": {"KoopmanOperator": "latent dynamics"},
    "health_indicator_reconstruction": {"TrajectorySimilarity": "inference"},
    "survival_likelihood": {"SurvivalDistribution": "inference", "EncodedRegressor": "network assembly"},
    "target_distance_contrastive": {"ReadoutAfterContrastive": "readout training"},
    "adversarial_censoring": {"Alternating": "stage scheduling", "RULDiscriminator": "discriminator"},
    "contrastive_divergence": {"ConvolutionalRBM": "energy-based pretraining"},
}
TESTED = {
    "tests/test_v01_api.py": {
        "Standard": {"DirectRegression": "optimization"},
        "Frozen": {"CVAE": "fine_tuning", "AE": "fine_tuning"},
        "Joint": {"CVAE": "fine_tuning"},
        "FlipoutLSTMEncoder": {"FlipoutRegression": "encoder"},
        "DeepEnsemble": {"DeepEnsembleRegression": "member_factory and aggregation"},
        "LSTMAutoencoder": {"Similarity": "architecture"},
    },
    "tests/test_bayesrul.py::test_all_methods_fit_and_predict": {
        "PositiveGaussianHead": {name: "regressor" for name in (
            "DeepEnsembleRegression", "FlipoutRegression", "HeteroscedasticRegression",
            "LocalReparameterizationRegression", "MCDropoutRegression", "RadialVariationalRegression",
        )},
    },
    "tests/test_compatibility_contracts.py": {
        "MAELoss": {"DirectRegression": "losses.supervised", "AE": "regression_loss"},
        "SquaredErrorLoss": {"DirectRegression": "losses.supervised", "AE": "regression_loss"},
    },
}
OUTPUTS = {
    "AffineMomentHead": "Predictive location and variance",
    "AutoencoderPretraining": "Sensor-window reconstruction and transferable encoding",
    "ConditionedOperator": "Time-dependent observable transition matrix",
    "DeepEnsemble": "Independent predictive Gaussian member parameters",
    "DistillationRegressor": "Student point RUL",
    "EncodedRegressor": "The prediction contract of its configured head",
    "GaussianRUL": "Conditional predictive Gaussian parameters",
    "GaussianRegressionHead": "Time-conditioned displacement moments",
    "KoopmanOperator": "Propagated latent observables",
    "LeastSquaresReadout": "Linear coefficients and projected observations",
    "Linear": "Affine output tensor with unchanged leading axes",
    "LSTMAutoencoder": "Masked reconstruction and scalar health-indicator sequence",
    "MultiHeadSelfAttention": "Contextualized sequence preserving feature width",
    "RULDiscriminator": "Real and generated sample logits",
    "SMSAE": "Masked reconstruction and scalar health-indicator sequence",
    "SameConv1d": "Convolutional features with SAME padding",
    "SameConv2d": "Convolutional maps with SAME padding",
    "SurvivalDistribution": "Residual-life probabilities and point summaries",
    "WeightPosterior": "Sampled weights, posterior moments and KL",
    "dropout_inference": "Prediction samples with module modes restored",
    "gaussian_moments": "Predictive Gaussian location and scale",
    "prediction_interval": "Lower and upper predictive bounds",
    "predict_health_indicator": "Ordered health trajectory",
    "TrajectorySimilarity": "Matched reference scores and RUL estimate",
    "VariationalAffine": "Affine activations with Bayesian weight uncertainty",
    "LinearFlipout": "Stochastic affine activations with Flipout sign perturbations",
}
FALLBACK_OUTPUT = {
    "contracts": "Defined by the concrete implementation",
    "layers": "Tensor or state values as specified by forward",
    "losses": "Loss tensor, reduced according to the objective",
    "networks": "Point RUL per window for registered point architectures",
    "projectors": "Representation produced by the configured transformation",
    "regressors": "Prediction specified by the head contract",
    "training": "Parameter selection or training lifecycle policy",
}


def output_contract(obj, variants, contracts, role):
    values = set()
    for registry, key in variants:
        entry = contracts.get(registry, {}).get(key, {})
        value = entry.get("representation") or entry.get("output")
        if value:
            values.add(value)
    return OUTPUTS.get(obj.__name__) or ", ".join(sorted(values)) or FALLBACK_OUTPUT.get(role, "")


def compatibility_rows(targets, options, roles, methods, *, include_untested=False):
    """Report each configured and candidate pairing at its actual evidence level."""
    from scripts.generate_model_catalog import (
        ARCHITECTURE_ROLES, INTERNAL_REFERENCE, configured_architectures, configured_objectives, selection_id,
    )
    from rulforge import component_catalog, reconstruction_architectures

    catalog = component_catalog()
    named = {name: obj for obj, (_, name, module) in targets.items()
             if module != "rulforge.methods" and name not in INTERNAL_REFERENCE}
    selected = {selection: obj for obj, variants in options.items() for selection in variants}
    public = set(named.values())
    method_pages = {name: page for page, name, module in targets.values() if module == "rulforge.methods"}
    rows = {}
    seen = defaultdict(set)

    def add(obj, method, slot, profile, status, evidence, *, used=False, selectable=True):
        if obj not in public:
            return
        name = targets[obj][1]
        scope = reuse_metadata(obj)
        role = roles.get(obj, "networks")
        key = (name, method, slot, profile)
        if key in rows and rows[key]["compatibility_status"] == "VERIFIED":
            return
        rows[key] = dict(component=name, estimator=method, injection_slot=slot, configuration=profile,
                         role=role, required_capabilities="; ".join(scope["required_capabilities"]),
                         output_contract=output_contract(obj, options[obj], catalog, role),
                         reuse_scope=scope["reuse_scope"], used_by=used, selectable=selectable,
                         compatibility_status=status, evidence=evidence)
        seen[obj].add(method)

    for name, metadata in methods.items():
        for profile, config in metadata["configurations"].items():
            for slot, value in configured_architectures(name, config).items():
                registry = ARCHITECTURE_ROLES.get(slot.rsplit("_", 1)[-1])
                key = profile if registry == "model" and name == "DirectRegression" else selection_id(value)
                obj = selected.get((registry, key))
                if registry == "model" and name == "DirectRegression" and obj is not None:
                    add(obj, name, "architecture", profile, "VERIFIED",
                        "docs/" + targets[obj][0] + ".rst. Executes fit and predict with the registered architecture.",
                        used=True)
                    continue
                if registry == "regressors" and key in {"linear", "masked_linear"}:
                    obj = named["Linear"]
                slot = ("head" if metadata["taxonomy"]["family"] == "survival" and slot == "regressor" else slot)
                add(obj, name, slot, profile, "CONDITIONAL",
                    "Configured component. Replacement must preserve the slot contract and geometry.", used=True,
                    selectable=slot in metadata["components"])
            for slot, value in configured_objectives(name, config).items():
                key = selection_id(value)
                obj = selected.get(("regression_losses", key)) or selected.get(("pretraining_losses", key))
                add(obj, name, "losses." + slot, profile, "CONDITIONAL",
                    "Configured objective. Its target and prediction contracts must match.", used=True, selectable=False)
            for component, slot in NATIVE.get(config["protocol"], {}).items():
                add(named[component], name, slot, profile, "CONDITIONAL",
                    "Built by the estimator. This slot describes implementation use.", used=True, selectable=False)
            case, alternatives = REPLACEMENT_EXAMPLES.get((name, profile), ("", {}))
            for slot, value in alternatives.items():
                registry = ARCHITECTURE_ROLES.get(slot.split()[-1].lower())
                obj = selected.get((registry, value)) or named.get(value.split(" with ")[0].rsplit(".", 1)[-1])
                if obj is None:
                    raise ValueError(f"No public target for {name} example {case} {value}")
                status = "VERIFIED" if case == "Custom composition" else "CONDITIONAL"
                detail = "Fit and predict with the selected component." if status == "VERIFIED" else "Constructor example. Requires the illustrated geometry and contract."
                add(obj, name, slot.lower().replace(" ", "_"), profile + " override", status,
                    "docs/" + method_pages[name] + ".rst. " + detail)

    for component, method, slot in (
        ("DeepEnsemble", "DeepEnsembleRegression", "ensemble construction"),
        ("WeightPosterior", "LocalReparameterizationRegression", "Bayesian affine layers"),
        ("WeightPosterior", "FlipoutRegression", "Bayesian affine layers"),
        ("WeightPosterior", "RadialVariationalRegression", "Bayesian affine layers"),
        ("SMSAE", "Similarity", "architecture"),
        ("AutoencoderPretraining", "AE", "pretraining architecture"),
    ):
        add(named[component], method, slot, "scientific recipe", "CONDITIONAL",
            "The recipe constructs this component with its native contract.", used=True, selectable=False)

    for key, row in reconstruction_architectures().items():
        obj = named[row["name"]]
        for method in ("AE", "Similarity"):
            compatible = method in row["consumers"]
            add(obj, method, "architecture", key, "VERIFIED" if compatible else "INCOMPATIBLE",
                "Registry contract checked by test_architecture_selection_requires_scientific_compatibility. "
                + ("The named architecture has an executable method example."
                   if compatible else "The registered representation fails the estimator contract."))

    for obj, role in roles.items():
        for method in reuse_metadata(obj)["compatible_consumers"]:
            add(obj, method, role[:-1], "injection", "VERIFIED", "tests/test_release_integration.py")

    for evidence, components in TESTED.items():
        for component, consumers in components.items():
            for method, slot in consumers.items():
                configured = component in {"DeepEnsemble", "PositiveGaussianHead"}
                add(named[component], method, slot, "configured use" if configured else "injection",
                    "VERIFIED", evidence, used=configured, selectable=not configured)
    for loss in ("MAELoss", "SquaredErrorLoss"):
        for method in ("CoxPH", "DeepHit", "DiscreteWeibullRUL", "WeibullRUL"):
            add(named[loss], method, "survival objective", "direct use", "INCOMPATIBLE",
                "Point tensors do not supply durations, event indicators or distribution parameters.")

    if include_untested:
        for obj in public:
            for name in set(methods) - seen[obj]:
                add(obj, name, "", "", "NOT_TESTED", "No configured use or exercised injection recorded.", selectable=False)
    return [rows[key] for key in sorted(rows)]

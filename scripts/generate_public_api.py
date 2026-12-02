"""Regenerate or validate the versioned public API and architecture inventory."""

import argparse
import csv
from importlib import import_module
from inspect import isclass, signature
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "public_api.json"
NAMESPACES = (
    "rulforge", "rulforge.methods", "rulforge.data", "rulforge.losses",
    "rulforge.components.contracts", "rulforge.components.decoders",
    "rulforge.components.distributions", "rulforge.components.encoders",
    "rulforge.components.inference", "rulforge.components.layers", "rulforge.components.losses",
    "rulforge.components.networks", "rulforge.components.operators", "rulforge.components.projectors",
    "rulforge.components.regressors", "rulforge.components.training",
)
ALIAS_NAMESPACES = ("rulforge.components", "rulforge.evaluation", "rulforge.losses")
ESTIMATOR_MEMBERS = ("fit", "predict", "evaluate", "save_checkpoint", "load_checkpoint")
DEPENDENCY_SIGNATURE_TAIL = {"Linear": ("device", "dtype")}


def public_callable_names(obj):
    """Select methods declared by the class, including directly callable policies."""
    names = {key for key in vars(obj) if (not key.startswith("_") or key == "__call__")
             and callable(getattr(obj, key))}
    if getattr(getattr(obj, "forward", None), "__module__", "").startswith("rulforge."):
        names.add("forward")
    if obj.__name__ == "FeatureExtractor":
        names.add("output_shape")
    return sorted(names)


def resolve(path):
    parts = path.split(".")
    for size in range(len(parts) - 1, 0, -1):
        try:
            obj = import_module(".".join(parts[:size]))
        except ModuleNotFoundError as error:
            if error.name not in {".".join(parts[:index]) for index in range(1, size + 1)}:
                raise
            continue
        for attribute in parts[size:]:
            obj = getattr(obj, attribute)
        return obj
    raise ImportError("Cannot resolve " + path)


def callable_signature(obj, *, dependency_tail=()):
    """Describe a call without inheriting Torch's variadic Module base signature."""
    from torch import nn

    if isclass(obj) and obj.__init__ in (object.__init__, nn.Module.__init__):
        return "()"
    sig = signature(obj)
    if getattr(obj, "__module__", "").startswith("torch."):
        sig = sig.replace(parameters=[p.replace(annotation=p.empty) for p in sig.parameters.values()
                                      if p.name not in dependency_tail], return_annotation=sig.empty)
    # Older Python renders Optional as Union[T, NoneType].
    return re.sub(r"Union\[([\w.]+), NoneType\]", r"Optional[\1]", str(sig))


def architecture_support(catalog):
    """Describe consumers that own their graph, objective or lifecycle."""
    from rulforge import complete_architectures, methods, reconstruction_architectures

    complete = complete_architectures()
    reconstruction = reconstruction_architectures()
    specific_reasons = {
        "DeepEnsembleRegression": "The ensemble owns member creation, independence checks and aggregation. Use member_factory for a complete member.",
        "RVE": "The recipe requires recurrent latent sampling and the variational regression objective.",
        "FlipoutRegression": "The recipe owns posterior sampling and weight KL. The sampled recurrent encoder selects the recurrent recipe.",
        "KIDM": "The recipe couples observable dynamics, least-squares readout and reconstruction.",
        "KoopmanVAE": "The recipe couples a variational state, Koopman dynamics and reconstruction.",
        "RBM": "The recipe owns contrastive divergence and a subsequent supervised readout.",
        "SRGAN": "The recipe coordinates separate adversarial networks and evidence-based regression.",
        "StatisticalPseudoLabels": "The recipe owns teacher training, pseudo-label generation and student distillation.",
    }
    inputs = {
        "AE": ["registered identifier"],
        "DirectRegression": ["registered identifier", "torch.nn.Module"],
        "Similarity": ["registered identifier", "torch.nn.Module", "factory"],
    }
    results = {}
    for name in sorted(methods.__all__):
        method = catalog[name]
        parameters = signature(getattr(methods, name)).parameters
        selectors = dict((legacy, canonical) for legacy, canonical in (
            ("model", "architecture"), ("preset", "architecture"), ("autoencoder", "architecture"),
            ("backbone", "encoder"), ("lr", "learning_rate"),
            ("omega_1", "reconstruction_weight"), ("omega_2", "supervision_weight"),
            ("delta_T", "time_step"), ("lam", "variance_penalty"),
        ) if legacy in parameters and canonical in parameters)
        selector = "architecture" if name in inputs else None
        if bool(selector) != ("architecture" in parameters):
            raise ValueError("Audit the architecture selector on " + name)
        reason = specific_reasons.get(name)
        if reason is None and selector is None:
            family = method["taxonomy"]["family"]
            reason = {
                "direct_regression": "The estimator owns the conditional Gaussian network and its inference or posterior procedure.",
                "representation_learning": "The estimator owns the arrangement of modules required by its scientific training objective.",
                "survival": "The estimator owns the likelihood, event target semantics and survival prediction contract.",
            }[family]
        ids = sorted(complete) if name == "DirectRegression" else sorted(
            key for key, row in reconstruction.items() if name in row["consumers"])
        results[name] = dict(selector=selector, accepted_architectures=inputs.get(name, []),
                             identifiers=ids, aliases=selectors, reason=reason,
                             components=[slot for slot in method["components"] if slot != selector])
    return results


def snapshot():
    from rulforge import complete_architectures, component_catalog, method_catalog, reconstruction_architectures
    from rulforge.components._reuse import reuse_metadata
    from rulforge.components._registry import _HISTORICAL_ENCODER_IDS
    from rulforge.methods.direct_regression.deterministic.direct_regression import _ARCHITECTURE_IDS, _SELECTIONS
    from rulforge.evaluation.evaluator import REGISTRY
    from rulforge.evaluation.metrics import survival

    catalog = method_catalog()
    support = architecture_support(catalog)
    aliases = {}
    for path in ALIAS_NAMESPACES:
        module = import_module(path)
        for name in module.__all__:
            aliases.setdefault(id(getattr(module, name)), set()).add(path + "." + name)

    symbols = []
    for path in NAMESPACES:
        module = import_module(path)
        for name in sorted(module.__all__):
            if path == "rulforge.losses" and name == "available_losses":
                continue
            obj = getattr(module, name)
            canonical = path + "." + name
            kind = "class" if isclass(obj) else "function" if callable(obj) else "data"
            members = {}
            if kind == "class":
                keys = ESTIMATOR_MEMBERS if name in support else public_callable_names(obj)
                members = {key: callable_signature(getattr(obj, key)) for key in keys}
            role = ("estimator" if name in support else path.rsplit(".", 1)[-1]
                    if path != "rulforge" else "metadata" if kind == "data" else "discovery and evaluation")
            if path.startswith("rulforge.components."):
                metadata = reuse_metadata(obj)
            else:
                metadata = dict(optional_dependencies=())
            dependency_tail = DEPENDENCY_SIGNATURE_TAIL.get(name, ())
            symbols.append(dict(
                symbol=name, canonical_import=canonical, functional_role=role, kind=kind,
                signature=callable_signature(obj, dependency_tail=dependency_tail) if callable(obj) else None,
                callable_signatures=members, public_status="public",
                aliases=sorted(aliases.get(id(obj), set()) - {canonical}),
                optional_dependencies=list(metadata["optional_dependencies"]),
                dependency_defined_optional_parameters=list(dependency_tail),
            ))
    identities = [id(resolve(row["canonical_import"])) for row in symbols]
    if len(identities) != len(set(identities)):
        raise ValueError("A public symbol has multiple canonical paths")
    registry = {}
    for role, entries in component_catalog().items():
        if role == "training_protocols":
            registry[role] = {key: row["id"] for key, row in entries.items()}
        elif role == "evaluation_metrics":
            registry[role] = {}
            for key, metric in REGISTRY.items():
                function = metric.function or getattr(survival, key)
                registry[role][key] = function.__module__ + "." + function.__qualname__
        else:
            registry[role] = {key: row["implementation"] for key, row in entries.items()}
    for role, entries in (("architecture", complete_architectures()), ("reconstruction_architecture", reconstruction_architectures())):
        registry[role] = {key: row["implementation"] for key, row in entries.items()}
    registry["method_configurations"] = {name: sorted(row["configurations"]) for name, row in catalog.items()}
    registry["component_aliases"] = {"encoders": dict(_HISTORICAL_ENCODER_IDS)}
    registry["architecture_aliases"] = {
        "DirectRegression": {alias: _ARCHITECTURE_IDS[preset] for alias, preset in sorted(_SELECTIONS.items())
                             if alias != _ARCHITECTURE_IDS[preset]},
        "Similarity": {"lstm": "lstm_autoencoder"},
    }
    return dict(schema_version=1, symbols=sorted(symbols, key=lambda row: row["canonical_import"]),
                registry=registry, architecture_support=support)


def write_reports(data, directory):
    with (directory / "PUBLIC_IMPORT_AUDIT.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("symbol", "canonical_import", "namespace_depth", "explicit_export", "resolves", "aliases"))
        for row in data["symbols"]:
            module, _, name = row["canonical_import"].rpartition(".")
            writer.writerow((name, row["canonical_import"], len(module.split(".")),
                             name in import_module(module).__all__, resolve(row["canonical_import"]) is not None,
                             " ".join(row["aliases"])))
    with (directory / "ARCHITECTURE_SUPPORT.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("estimator", "architecture_selector", "accepted_architectures", "identifiers",
                         "compatibility_aliases", "component_customization", "reason"))
        for name, row in sorted(data["architecture_support"].items()):
            writer.writerow((name, row["selector"], "; ".join(row["accepted_architectures"]),
                             " ".join(row["identifiers"]),
                             " ".join("{}={}".format(*pair) for pair in sorted(row["aliases"].items())),
                             " ".join(row["components"]), row["reason"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    data = snapshot()
    content = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if args.reports:
        write_reports(data, args.reports)
    if args.check:
        if not MANIFEST.exists() or MANIFEST.read_text(encoding="utf-8") != content:
            print("Public API manifest differs. Review the API change before regenerating.")
            return 1
    else:
        MANIFEST.write_text(content, encoding="utf-8")
    print("{} public exports and {} estimator signatures".format(
        len(data["symbols"]), len(data["architecture_support"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())

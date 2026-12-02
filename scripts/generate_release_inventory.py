"""Export release catalogue and compatibility evidence from the live package."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

from generate_model_catalog import (
    ARCHITECTURE_ROLES, COMPLETE_NETWORKS, INTERNAL_REFERENCE,
    ROOT, component_classifications, configured_architectures, configured_objectives,
    inventory, sections, selection_id,
)

import rulforge
from rulforge.components._reuse import reuse_metadata
from scripts._composition_evidence import REPLACEMENT_EXAMPLES


def write_csv(directory, filename, fields, rows):
    with (directory / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Git SHA of the candidate source")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    groups, options, complete = inventory()
    targets = {obj: (page, name, module) for page, name, module, obj in sections(groups)}
    by_name = {obj.__name__: obj for obj in targets}
    selections = {selection: obj for obj, variants in options.items() for selection in variants}
    roles = {obj: role for role, grouped in component_classifications(targets, options).items()
             for objects in grouped.values() for obj in objects}
    catalog = rulforge.component_catalog()
    defaults, compatible = defaultdict(set), defaultdict(set)
    dependencies, matrix, architectures = [], [], []

    def implementation(obj):
        return obj.__module__ + "." + obj.__name__ if obj else ""

    def dependency(method, config, role, selection, obj, status, evidence):
        row = (method, config, role, selection, implementation(obj), status, evidence, args.revision)
        matrix.append(row)
        if status == "DEFAULT":
            dependencies.append(row)
            defaults[obj].add((method, config, role))
        elif status == "VERIFIED_COMPATIBLE" and obj is not None:
            compatible[obj].add(method)

    configs = rulforge.method_catalog()
    for name, method in configs.items():
        for variant, config in method["configurations"].items():
            for slot, selected in sorted(configured_architectures(name, config).items()):
                role = ARCHITECTURE_ROLES.get(slot.rsplit("_", 1)[-1])
                key = selection_id(selected)
                obj = selections.get((role, key))
                if name == "DirectRegression" and role == "model" and variant in complete:
                    obj = selections.get(("model", variant))
                dependency(name, variant, slot, key, obj, "DEFAULT", "method_catalog default configuration")
            for slot, selected in sorted(configured_objectives(name, config).items()):
                key = selection_id(selected)
                obj = selections.get(("regression_losses", key)) or selections.get(("pretraining_losses", key))
                dependency(name, variant, "objective/" + slot, key, obj, "DEFAULT", "method_catalog training objective")
            dependency(name, variant, "training", config["protocol"], None, "DEFAULT", "method_catalog protocol")
            dependency(name, variant, "inference", config["prediction"], None, "DEFAULT", "method_catalog prediction")

            example, alternatives = REPLACEMENT_EXAMPLES.get((name, variant), ("", {}))
            for role, key in alternatives.items():
                registry = ARCHITECTURE_ROLES.get(role.split()[-1].lower())
                obj = selections.get((registry, key)) or by_name.get(key.split(" with ")[0].rsplit(".", 1)[-1])
                dependency(name, variant, role, key, obj, "VERIFIED_COMPATIBLE",
                           "{} in the documented fit/predict composition harness".format(example))

    for identifier, row in complete.items():
        architectures.append(("direct_regression", "deterministic", identifier, row["name"],
                              row["implementation"], "DirectRegression", "point RUL",
                              row["documentation"], args.revision))
    reconstructions = rulforge.reconstruction_architectures()
    reconstruction_names = {row["name"] for row in reconstructions.values()}
    for identifier, row in reconstructions.items():
        obj = by_name[row["name"]]
        architectures.append(("representation_learning", "reconstruction", identifier, row["name"],
                              row["implementation"], " ".join(row["consumers"]), row["representation"],
                              targets[obj][0], args.revision))
        for method in ("AE", "Similarity"):
            verified = method in row["consumers"]
            reason = "Registered scientific contract" if verified else "Incompatible scientific representation"
            dependency(method, identifier, "architecture", identifier, obj,
                       "VERIFIED_COMPATIBLE" if verified else "REJECTED", reason)
    for (family, group), names in COMPLETE_NETWORKS.items():
        for name in names:
            if name in reconstruction_names:
                continue
            obj = by_name[name]
            consumers = " ".join(sorted({method for method, _, _ in defaults[obj]}))
            architectures.append((family, group or "default", "", name, implementation(obj),
                                  consumers, "", targets[obj][0], args.revision))

    items = []
    for obj, (page, name, module) in targets.items():
        if module == "rulforge.methods":
            continue
        metadata = reuse_metadata(obj)
        role = roles.get(obj, "layer" if name in INTERNAL_REFERENCE else "architecture")
        selections_for_obj = sorted(options[obj])
        encoder_contracts = [catalog[registry][key] for registry, key in selections_for_obj if registry == "encoders"]
        global_consumers = metadata["compatible_consumers"]
        for method in global_consumers:
            dependency(method, "injected", role, name, obj, "VERIFIED_COMPATIBLE",
                       "tests/test_release_integration.py")
        items.append((
            implementation(obj), module + "." + name, role, metadata["reuse_scope"],
            "internal" if name in INTERNAL_REFERENCE else "public",
            " ".join("{}/{}".format(registry, key) for registry, key in selections_for_obj),
            "; ".join(sorted({row["sensor_input"] for row in encoder_contracts})),
            " ".join(sorted({row["representation"] for row in encoder_contracts})),
            " ".join(sorted({method for method, _, _ in defaults[obj]})),
            " ".join(sorted(compatible[obj])),
            "; ".join("/".join(row) for row in sorted(defaults[obj])),
            "; ".join(metadata["required_capabilities"]), metadata["experimental"],
            " ".join(metadata["optional_dependencies"]), page, args.revision,
        ))

    write_csv(args.output, "COMPONENT_INVENTORY.csv", (
        "implementation", "public_import", "role", "reuse_scope", "visibility", "registry_ids",
        "input_shape", "output_contracts", "current_consumers", "compatible_consumers",
        "default_configurations", "required_capabilities", "experimental", "dependencies", "documentation", "source_sha",
    ), sorted(items))
    fields = ("method", "configuration", "role", "selection", "implementation", "status", "evidence", "source_sha")
    write_csv(args.output, "COMPONENT_DEPENDENCIES.csv", fields, dependencies)
    write_csv(args.output, "COMPATIBILITY_MATRIX.csv", fields, matrix)
    write_csv(args.output, "ARCHITECTURE_CATALOG.csv", (
        "family", "group", "id", "architecture", "implementation", "consumers",
        "representation", "documentation", "source_sha",
    ), sorted(architectures))


if __name__ == "__main__":
    main()

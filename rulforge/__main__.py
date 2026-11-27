"""Command line for RULForge experiments."""
import argparse
import json

from . import (
    available_architectures, available_losses, available_methods, available_metrics, available_pretraining_losses,
    available_regression_losses, available_training_protocols, component_catalog, experiment,
)
from .configs import BAYESRUL_METHODS, read_overrides
from .configs._model_names import FAMILIES, resolve_method


def main(argv=None):
    """Run the RULForge command-line interface.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line arguments. None reads the process arguments. Default is
        ``None``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    catalog = subcommands.add_parser("list", help="List predefined models and reusable components")
    catalog.add_argument("kind", choices=("models", "methods", "architectures", "losses", "metrics",
                                          "protocols", "pretraining-losses", "regression-losses", "components"))
    catalog.add_argument("--include-hidden", action="store_true", help="Include legacy-only identifiers in list methods")
    train = subcommands.add_parser("train", help="Fit and evaluate one experiment")
    train.add_argument("--method", default="lstm", help="Family, preset identifier or modular. See list models")
    train.add_argument("--variant", help="Variant of the selected family")
    train.add_argument("--dataset", help="Dataset identifier, for example FD001, NCMAPSS or FEMTO1")
    train.add_argument("--config", help="JSON file containing partial preset overrides")
    train.add_argument("--epochs", type=int, help="Override the downstream training epoch limit")
    train.add_argument("--seed", type=int)
    train.add_argument("--device", help="Torch device. By default, use CUDA when available")
    train.add_argument("--metrics", nargs="+", default=None, help="Metric names. Defaults to the preset")
    train.add_argument("--report", help="Write a strict JSON evaluation report to a new path")
    train.add_argument("--checkpoint", help="Save a loadable model checkpoint")
    args = parser.parse_args(argv)
    if args.command == "list":
        functions = {
            "architectures": available_architectures, "losses": available_losses, "metrics": available_metrics,
            "protocols": available_training_protocols, "pretraining-losses": available_pretraining_losses,
            "regression-losses": available_regression_losses, "components": component_catalog,
        }
        if args.kind == "methods":
            result = available_methods(include_hidden=args.include_hidden)
        elif args.kind == "models":
            result = {name: dict(name=entry.display_name, variants=tuple(entry.variants))
                      for name, entry in sorted(FAMILIES.items())}
        else:
            result = functions[args.kind]()
        print(json.dumps(result, indent=2))
        return
    try:
        overrides = dict(read_overrides(args.config))
        if args.epochs is not None:
            overrides["epochs"] = args.epochs
            graph_training = overrides.get("graph_training", {})
            if "num_epochs" in graph_training:
                overrides["graph_training"] = dict(graph_training, num_epochs=args.epochs)
        if args.metrics is not None:
            overrides["evaluation"] = dict(overrides.get("evaluation", {}), metrics=args.metrics)
        preset = resolve_method(args.method, args.variant)
        seed = args.seed if args.seed is not None or preset in BAYESRUL_METHODS else 0
        run = experiment(preset, args.dataset, overrides=overrides, seed=seed, device=args.device)
        run.fit()
        report = run.evaluate(output_path=args.report)
        if args.checkpoint:
            run.save_checkpoint(args.checkpoint)
        print(json.dumps(report["metrics"], allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

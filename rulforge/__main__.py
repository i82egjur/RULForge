"""List the models and reusable components available in RULForge."""
import argparse
import json

from . import available_losses, available_metrics, available_models, component_catalog


class CLI:
    @staticmethod
    def main(argv=None):
        """Display the requested catalog in JSON."""
        listings = dict(models=lambda: available_models(include_survival=True), losses=available_losses, metrics=available_metrics,
                        components=component_catalog)
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=("list",))
        parser.add_argument("kind", choices=tuple(listings))
        args = parser.parse_args(argv)
        print(json.dumps(listings[args.kind](), indent=2))


if __name__ == "__main__":
    CLI.main()


main = CLI.main

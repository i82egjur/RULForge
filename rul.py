"""Compatibility import and command line for the RULForge public API."""
from rulforge import (
    available_architectures, available_losses, available_methods, available_metrics,
    available_pretraining_losses, available_regression_losses, available_training_protocols,
    available_models, model_catalog, component_catalog, Evaluator, evaluate_predictions, experiment, load_config, load_model,
)
from rulforge import __all__
from rulforge.__main__ import main


if __name__ == "__main__":
    main()

"""Shared RUL evaluation."""
from .evaluator import Evaluator, native

__all__ = ["Evaluator", "available_metrics", "evaluate_predictions"]

available_metrics = Evaluator.available_metrics


evaluate_predictions = Evaluator.evaluate_predictions

"""Shared RUL evaluation."""
from .evaluator import Evaluator, native

__all__ = ["Evaluator", "available_metrics", "evaluate_predictions"]

available_metrics = Evaluator.available_metrics


def evaluate_predictions(y_true, y_pred=None, *, metrics=None, output_path=None, **inputs):
    """Score all or selected metrics and return a JSON-ready report.

    Parameters
    ----------
    y_true : array-like
        Observed RUL of shape (observations,) or (observations, 1), in dataset
        units.
    y_pred : array-like or None
        Point forecasts aligned with y_true and in the same units. An available
        predictive mean takes precedence. Default is ``None``.
    metrics : sequence of str or None
        Metric names. None selects every metric. Default is ``None``.
    output_path : str or path-like or None
        Destination for strict JSON. The file must not exist. Default is
        ``None``.
    **inputs : dict
        Additional inputs forwarded to Evaluator.evaluate.

    Returns
    -------
    dict
        JSON-ready report with None for unavailable metric values.

    Raises
    ------
    ValueError
        A metric, input shape, distribution or setting is invalid.
    FileExistsError
        The strict JSON report destination already exists.

    Examples
    --------
    >>> from rulforge import evaluate_predictions
    >>> report = evaluate_predictions([10, 25], [11, 23], metrics=["rmse"])
    >>> round(report["metrics"]["deterministic"]["rmse"]["value"], 3)
    1.581

    See Also
    --------
    rulforge.evaluation.evaluator.Evaluator.evaluate
    """
    return native(Evaluator().evaluate(y_true, y_pred, metrics=metrics, output_path=output_path, **inputs))

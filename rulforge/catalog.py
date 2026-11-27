"""Public discovery for independently selectable RULForge components."""
from rulforge.architectures.catalog import architecture_catalog
from rulforge.evaluation.catalog import metric_catalog
from rulforge.losses.catalog import objective_catalog, objective_names
from rulforge.trainers.protocols import PROTOCOLS


def available_training_protocols(*, modular_only=False):
    """List registered learning procedures.

    Parameters
    ----------
    modular_only : bool, optional
        Return only procedures selectable as training.protocol in a modular
        experiment. Other procedures are selected through their methodology.
    """
    return tuple(sorted(name for name, entry in PROTOCOLS.items()
                        if not modular_only or entry.modular_defaults is not None))


def available_pretraining_losses():
    """List registered preparation and representation objectives."""
    return objective_names("pretraining")


def available_regression_losses():
    """List registered downstream and joint prediction objectives."""
    return objective_names("regression")


def component_catalog(category=None):
    """Describe the components discoverable through the experiment API.

    Parameters
    ----------
    category : str or None, optional
        One of encoders, decoders, regressors, training_protocols,
        pretraining_losses, regression_losses or evaluation_metrics.
        None returns all seven categories.

    Returns
    -------
    dict
        Fresh metadata keyed by category and component identifier, or by
        component identifier when a category is specified.
    """
    procedures = {}
    for name, entry in PROTOCOLS.items():
        values = entry._asdict()
        values.pop("modular_defaults")
        plan = entry.plan.func if hasattr(entry.plan, "func") else entry.plan
        values["plan"] = plan.__module__ + "." + plan.__qualname__
        procedures[name] = dict(values, id=name, modular=entry.modular_defaults is not None)
    result = dict(architecture_catalog(), training_protocols=procedures,
                  pretraining_losses=objective_catalog("pretraining"),
                  regression_losses=objective_catalog("regression"), evaluation_metrics=metric_catalog())
    if category is None:
        return result
    if category not in result:
        raise ValueError("Unknown component category {!r}. Choose from {}".format(category, ", ".join(result)))
    return result[category]

"""Public discovery for independently selectable RULForge components."""
from rulforge.components._catalog import architecture_catalog
from rulforge.components._reconstruction import reconstruction_architectures
from rulforge.components._reuse import reuse_metadata
from rulforge.evaluation.catalog import metric_catalog
from rulforge.components._loss_catalog import objective_catalog, objective_names
from rulforge.methods._protocols import PROTOCOLS


def available_training_protocols(*, modular_only=False):
    """List the available learning procedures.

    Parameters
    ----------
    modular_only : bool, optional
        Include only protocols with modular configuration defaults.

    Returns
    -------
    tuple of str
        Sorted training protocol identifiers.
    """
    return tuple(sorted(name for name, entry in PROTOCOLS.items()
                        if not modular_only or entry.modular_defaults is not None))


def available_pretraining_losses():
    """List registered preparation and representation objectives.

    Returns
    -------
    tuple of str
        Names of objectives available for pretraining.
    """
    return objective_names("pretraining")


def available_regression_losses():
    """List registered downstream and joint prediction objectives.

    Returns
    -------
    tuple of str
        Names of objectives available for supervised or joint regression.
    """
    return objective_names("regression")


def component_catalog(category=None):
    """Describe the reusable architectures, losses and learning procedures.

    Parameters
    ----------
    category : str or None, optional
        One of encoders, projectors, decoders, regressors,
        training_protocols, pretraining_losses, regression_losses or
        evaluation_metrics. None returns all categories.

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
        procedures[name] = dict(values, id=name, modular=entry.modular_defaults is not None)
    result = dict(architecture_catalog(), training_protocols=procedures,
                  pretraining_losses=objective_catalog("pretraining"),
                  regression_losses=objective_catalog("regression"), evaluation_metrics=metric_catalog())
    for role, rows in result.items():
        if role not in ("training_protocols", "evaluation_metrics"):
            for entry in rows.values():
                entry.update(reuse_metadata(entry["implementation"]))
    if category is None:
        return result
    if category not in result:
        raise ValueError("Unknown component category {!r}. Choose from {}".format(category, ", ".join(result)))
    return result[category]


def available_methods():
    """Return the names of public estimator classes.

    Returns
    -------
    tuple of str
        Sorted names of public estimator classes.
    """
    from . import methods

    return tuple(sorted(methods.__all__))


def complete_architectures():
    """Describe complete point networks by their canonical architecture identifiers.

    Returns
    -------
    dict
        Metadata keyed by the names accepted by DirectRegression. The
        preset field identifies the corresponding configuration on disk.
    """
    from .methods.direct_regression.deterministic.direct_regression import _ARCHITECTURES, _ARCHITECTURE_IDS

    architectures = {}
    for preset, identifier in sorted(_ARCHITECTURE_IDS.items(), key=lambda item: item[1]):
        network = _ARCHITECTURES[preset]
        family = network.__module__.split(".")[-2]
        architectures[identifier] = dict(
            preset=preset, name=network.__name__,
            family=family,
            implementation=network.__module__ + "." + network.__name__,
            constructor="DirectRegression(model={!r})".format(identifier),
            documentation="models/direct_regression/available_architectures/{}/{}".format(
                family, network.__name__),
        )
    return architectures


def _configuration(preset, constructor, implementation, *, overrides=None):
    from .configs import ROOT, load_config, preset_path
    from .methods._catalog import describe_preset
    from .methods._protocols import protocol_name

    config = load_config(preset, overrides=overrides)
    name = protocol_name(config["training"])
    protocol = PROTOCOLS[name]
    return dict(
        constructor=constructor, protocol=name, stages=protocol.stages, data=protocol.data,
        transfer=protocol.transfer, losses=config["losses"], default_config=config,
        preset=preset, preset_file=str(preset_path(preset).relative_to(ROOT.parent)),
        **describe_preset(preset, implementation, config),
    )


def method_catalog(name=None):
    """Describe public methods, their scientific configurations and components.

    Parameters
    ----------
    name : str or None, optional
        Public estimator class name. None selects all estimators.

    Returns
    -------
    dict
        Metadata for one estimator, or a mapping from estimator names to
        their metadata. Each entry describes its constructor, component
        slots and predefined configurations.
    """
    from inspect import signature

    from . import methods
    from .components.direct_regression.variational.recurrent_network import BayesianRUL
    from .methods._catalog import method_taxonomy
    from .methods.direct_regression.deterministic.direct_regression import _ARCHITECTURES, _ARCHITECTURE_IDS

    slots = {"model", "architecture", "backbone", "encoder", "projector", "regressor", "decoder",
             "autoencoder", "head", "teacher_encoder", "teacher_projector", "teacher_regressor",
             "observable_projector", "fine_tuning", "optimization", "member_factory", "reconstruction_loss", "regression_loss"}
    if name is not None and name not in methods.__all__:
        raise ValueError("Unknown method {!r}. See available_methods().".format(name))
    entries = {}
    for public_name in (available_methods() if name is None else (name,)):
        cls = getattr(methods, public_name)
        parameters = signature(cls)
        required = (parameter.name + "=..." for parameter in parameters.parameters.values()
                    if parameter.default is parameter.empty)
        constructor = "{}({})".format(public_name, ", ".join(required))
        configurations = {}
        if public_name in methods.survival.__all__:
            protocol = PROTOCOLS["survival_likelihood"]
            citation, url = cls._reference
            configurations["default"] = dict(
                constructor=constructor, protocol="survival_likelihood", stages=protocol.stages,
                data=protocol.data, transfer=protocol.transfer, losses={key: key for key in cls._losses},
                prediction="residual survival distribution and point RUL", default_config=None,
                preset=None, preset_file=None, reference=dict(citation=citation, url=url, source_kind="publication"),
            )
        elif public_name == "DirectRegression":
            configurations["default"] = _configuration("modular", constructor, None)
            for preset, network in sorted(_ARCHITECTURES.items()):
                identifier = _ARCHITECTURE_IDS[preset]
                configurations[identifier] = _configuration(
                    preset, "DirectRegression(model={!r})".format(identifier), network)
        elif public_name == "AE":
            configurations["default"] = _configuration(
                "modular", constructor, None, overrides={"training": {"protocol": "window_reconstruction"}})
            configurations["cnn_autoencoder"] = _configuration(
                "cnn_autoencoder", 'AE(architecture="cnn_autoencoder")', cls._network)
        else:
            key = "convolutional" if public_name == "FlipoutRegression" else "default"
            configurations[key] = _configuration(cls._preset, constructor, cls._network)
            if public_name == "FlipoutRegression":
                configurations["recurrent"] = _configuration(
                    "bayesian_lstm", 'FlipoutRegression(backbone="lstm")', BayesianRUL)
        entries[public_name] = dict(
            name=public_name, implementation=cls.__module__ + "." + cls.__name__,
            constructor=public_name + str(parameters),
            components=tuple(key for key in parameters.parameters if key in slots),
            configurations=configurations,
            taxonomy=method_taxonomy(public_name, cls),
        )
    return entries if name is None else entries[name]

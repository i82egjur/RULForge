"""Compose trainer stages for the supported lifecycle categories."""
from functools import partial

from .adversarial import AdversarialTrainer
from .base import BaseTrainer
from .protocols import PROTOCOLS
from .supervised import point_plan


def available_trainers():
    """List the registered trainer categories.

    Returns
    -------
    tuple of str
        Registered trainer category names.
    """
    return ("supervised", "dynamics", "reconstruction", "relational", "generative", "adversarial")


def build_trainer(name, *, stages=None, trainer_class=None, **components):
    """Construct the trainer for a registered optimization category.

    Parameters
    ----------
    name : str
        Registered component name.
    stages : callable or None
        Stage factory returning the preparation and downstream stage sequences.
        Default is ``None``.
    trainer_class : type or None
        Optional subclass of :class:`rulforge.trainers.BaseTrainer`. Default is
        ``None``.
    **components : dict
        Keyword options passed through to the component or operation.

    Returns
    -------
    rulforge.trainers.BaseTrainer
        Trainer initialized with the supplied components and stage plan.
    """
    if name not in available_trainers():
        raise ValueError("Unknown trainer category: {}".format(name))
    if name == "adversarial":
        return (trainer_class or AdversarialTrainer)(**components)
    if name == "supervised":
        if stages is None and components.get("optimization_strategy") is None:
            raise TypeError("Supervised fitting requires an optimization strategy")
        objective = components.pop("training_objective", None)
        validation = components.pop("validation", None)
        stages = stages or partial(point_plan, training_objective=objective, validation=validation)
    elif not callable(components.get("pretraining_loss")):
        raise TypeError("{} fitting requires a callable representation objective".format(name))
    elif name == "dynamics":
        if not callable(getattr(components.get("model"), "forward_pair", None)):
            raise TypeError("Dynamics fitting requires a paired model forward")
        stages = PROTOCOLS["variational_latent_dynamics"].plan
    elif name == "generative":
        model = components.get("pretraining_components")
        for operation in ("prepare_visible", "hidden_sample", "visible_sample", "phase_statistics"):
            if not callable(getattr(model, operation, None)):
                raise TypeError("Pretraining model requires " + operation)
        stages = PROTOCOLS["contrastive_divergence"].plan
    elif not callable(stages):
        raise TypeError("{} fitting requires a stage plan".format(name))
    return (trainer_class or BaseTrainer)(stages=stages, **components)

"""Stage plans and validation objectives for supervised trainers."""
from functools import partial

import torch

from .base import Stage
from .strategies.optimization import optimization
from rulforge.trainers.prediction import point_validation_score
from rulforge.trainers._state import binary_event_targets, paired_vectors


def point_plan(trainer, training_objective=None, validation=None):
    """Build the point training stages.

    Parameters
    ----------
    trainer : rulforge.trainers.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    training_objective : callable or None
        Optional per-batch objective overriding the downstream point loss.
        Default is ``None``.
    validation : callable or None
        Optional validation hook accepting the model. None uses the configured
        point criterion when available. Default is ``None``.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    data = trainer.loaders

    def objective(model, batch):
        inputs, targets = batch
        return trainer.regression_loss(*paired_vectors(model(inputs), targets))

    if validation is None and trainer.validation_loss is not None and data.validation is not None:
        validation = lambda model: point_validation_score(
            model, data.validation, data.scale or 1., trainer.device, criterion=trainer.validation_loss)
    return (), (Stage("regression", trainer.model, data.train, trainer.hyperparameters["epochs"],
                      training_objective or objective, trainer.optimization_strategy, trainer.fine_tuning_strategy,
                      validation, trainer.hyperparameters.get("early_stopping")),)


def paired_regression_stage(trainer, train, validation, optimization, *, start_epoch=None):
    """Fit point RUL in the paired preparation plan's normalized units."""
    config = trainer.hyperparameters

    def objective(model, batch):
        return trainer.regression_loss(*paired_vectors(model(batch[0]), batch[1]))

    validate = partial(point_validation_score, loader=validation, scale=1.,
                       device=trainer.device, criterion=trainer.validation_loss)
    return Stage("regression", trainer.model, train, config["epochs"],
                 objective, optimization, trainer.fine_tuning_strategy,
                 validate, config["early_stopping"], start_epoch=start_epoch)


def point(model, x):
    """Select the point prediction from the model result.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    x : torch.Tensor
        Floating-point input to this layer.

    Returns
    -------
    torch.Tensor
        Point output, selected as the first element when the model returns a
        tuple.
    """
    prediction = model(x)
    return prediction[0] if isinstance(prediction, tuple) else prediction


def batch_mean(loader, objective, device, scale=1., weighted=False):
    """Create a validation function that aggregates a batch objective.

    Parameters
    ----------
    loader : iterable or None
        Batches matching the model's sampling contract.
    objective : callable
        Objective callable used by the training step or loss calculation.
    device : str or torch.device or None
        Execution device. Where auto-selection is supported, None selects
        available CUDA or CPU.
    scale : float
        Multiplicative factor converting normalized RUL values to their
        original units. Default is ``1.0``.
    weighted : bool
        Weight batch statistics by their number of observations. Default is
        ``False``.

    Returns
    -------
    callable
        Function accepting a model and returning a scaled validation loss.
    """
    def score(model):
        total, count = 0., 0
        for batch in loader:
            batch = tuple(x.to(device) for x in batch)
            weight = batch[0].size(0) if weighted else 1
            total += objective(model, batch).item() * weight
            count += weight
        if not count:
            raise ValueError("Validation loader has no usable batches")
        return total / count * scale
    return score


def supervised_plan(trainer):
    """Build the configured supervised training and validation stages.

    Parameters
    ----------
    trainer : rulforge.trainers.BaseTrainer
        Trainer supplying the model, loaders, objective and optimizer strategy.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    config = trainer.hyperparameters
    profile = config["training"]
    data = trainer.loaders
    model = trainer.model
    graph = profile["sampling"] == "graph"
    train = data.training_batches if graph else data.train
    valid = data.validation_batches if graph else data.validation
    criterion = trainer.regression_loss
    validate = trainer.validation_loss
    scale = 1. if graph or profile["objective"] == "cnn_rul" or data.scale is None else data.scale
    objective = profile["objective"]
    prediction = point
    validation = None

    def batch_loss(candidate, batch, loss=criterion):
        x, y = batch
        return loss(*paired_vectors(point(candidate, x), y))

    if objective == "gaussian":
        def batch_loss(candidate, batch, loss=criterion):
            x, y = batch
            mean, std = candidate(x)
            mean, target = paired_vectors(mean, y)
            return loss(mean, std.reshape_as(mean), target)

    elif objective == "bayesian":
        def batch_loss(candidate, batch):
            x, y = batch
            mean, sigma = candidate(x, sample=True)
            return criterion(mean, sigma, y, candidate.kl_loss())

        def prediction(candidate, x):
            means, _ = candidate(x, sample=True, n_samples=config["validation_draws"])
            return means.mean(dim=0)

    elif objective == "variational_rul":
        def variational(candidate, batch, loss):
            x, y = batch
            value, mean, logvar = candidate(x, return_latent=True)
            return loss(*paired_vectors(value, y), mean, logvar)

        batch_loss = partial(variational, loss=criterion)
        validation = batch_mean(data.validation, partial(variational, loss=validate), trainer.device)
    elif objective == "multitask":
        def batch_loss(candidate, batch, loss=criterion):
            x, y = batch
            return loss(candidate(x), binary_event_targets(y, config["auxiliary_events"]))
    elif objective == "cnn_rul":
        def batch_loss(candidate, batch):
            x, y = batch
            prediction = candidate(x)
            return criterion(prediction, candidate.align_targets(prediction, y))
    elif graph:
        batch_loss = lambda candidate, batch: candidate.loss(*batch)

    if profile.get("regularization"):
        regularizers = [module.regularization_loss for module in model.modules()
                        if callable(getattr(module, "regularization_loss", None))]
        unregularized = batch_loss

        def batch_loss(candidate, batch, **kwargs):
            return unregularized(candidate, batch, **kwargs) + sum(penalty() for penalty in regularizers)

    if profile.get("validation") == "objective":
        validation_objective = partial(batch_loss, loss=validate) if validate is not None else batch_loss
        validation = batch_mean(data.validation, validation_objective, trainer.device, weighted=True)
    if profile.get("validation") == "batch_mean":
        validation = batch_mean(data.validation,
                                lambda candidate, batch: validate(*paired_vectors(
                                    point(candidate, batch[0]), batch[1])),
                                trainer.device, scale)
    if validation is None:
        validation = lambda candidate: point_validation_score(
            candidate, valid, scale, trainer.device, partial(prediction, candidate), validate)
    epochs = config["graph_training"]["num_epochs"] if graph else config["epochs"]
    start_epoch = None
    if profile.get("builder") == "component_predictor" and profile["fine_tuning"] == "frozen":
        start_epoch = lambda _: trainer.encoder.eval()
    return (), (Stage("regression", model, train, epochs, batch_loss, trainer.optimization_strategy,
                      trainer.fine_tuning_strategy, validation, config["early_stopping"],
                      start_epoch=start_epoch),)


def distillation_plan(trainer):
    """Build the distillation training stages.

    Parameters
    ----------
    trainer : rulforge.trainers.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    config, data = trainer.hyperparameters, trainer.loaders
    teacher, teacher_loss, soft_loss, student_factory = trainer.pretraining_components
    teacher = teacher.to(trainer.device)

    def teach(model, batch):
        x, y = batch
        return teacher_loss(*paired_vectors(model(x), y))

    def distill(model, batch):
        x, y = batch
        teacher.eval()
        with torch.no_grad():
            target, prepared = teacher(x, return_input=True)
        prediction = model(prepared, extracted=True).view(-1)
        return (config["alpha"] * soft_loss(prediction, target.view(-1)) +
                (1 - config["alpha"]) * trainer.regression_loss(prediction, y.view(-1)))

    joint = trainer.fine_tuning_strategy
    pretrain = Stage("teacher", teacher, data.train, config["teacher_epochs"], teach,
                     optimization(config, lr="teacher_lr"), joint)
    def downstream():
        student = student_factory().to(trainer.device)
        trainer.model.load_state_dict(student.state_dict())
        yield Stage("distillation", trainer.model, data.train, 1, distill,
                    trainer.optimization_strategy, joint)

    return (pretrain,), downstream()

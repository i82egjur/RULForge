"""Shared supervised regression stage and point objective."""

from functools import partial

from rulforge.core.training.stage import Stage
from rulforge.core.tensors import paired_vectors
from rulforge.methods.direct_regression.validation import point_validation_score


def point_output(model, inputs):
    prediction = model(inputs)
    return prediction[0] if isinstance(prediction, tuple) else prediction


def point_objective(model, batch, loss):
    inputs, targets = batch
    return loss(*paired_vectors(point_output(model, inputs), targets))


def gaussian_objective(model, batch, loss):
    inputs, target = batch
    mean, std = model(inputs)
    mean, target = paired_vectors(mean, target)
    return loss(mean, std.reshape_as(mean), target)


def regression_stage(trainer, objective, validate, *, train=None, epochs=None,
                     optimization=None, start_epoch=None):
    """Assemble a downstream stage with the supplied objective and validation."""
    config = trainer.hyperparameters
    tuning = trainer.fine_tuning_strategy
    if start_epoch is None:
        start_epoch = getattr(tuning, "start_epoch", None)
    return Stage("regression", trainer.model, trainer.loaders.train if train is None else train,
                 config["epochs"] if epochs is None else epochs, objective,
                 trainer.optimization_strategy if optimization is None else optimization,
                 tuning, validate, config.get("early_stopping"), start_epoch=start_epoch)


def paired_regression_stage(trainer, train, validation, optimization, *, start_epoch=None):
    """Fit the readout in the paired preparation recipe's normalized units."""
    validate = partial(point_validation_score, loader=validation, scale=1.,
                       device=trainer.device, criterion=trainer.validation_loss)
    return regression_stage(
        trainer, partial(point_objective, loss=trainer.regression_loss), validate,
        train=train, optimization=optimization, start_epoch=start_epoch)

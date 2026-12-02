"""Shared masked sampling and validation for empirical RUL forecasts."""

from functools import partial

from rulforge.core.training.stage import Stage
from rulforge.core.training.validation import batch_mean


def observed_loss(loss, predictions, targets, censored):
    """Apply the objective to observed targets and return zero when all are
    censored.

    Parameters
    ----------
    loss : callable
        Objective applied to the supplied tensors.
    predictions : torch.Tensor
        Predicted values aligned with the targets.
    targets : torch.Tensor
        Reference values aligned with the predictions.
    censored : torch.Tensor
        Boolean or byte vector selecting censored observations to exclude.
    """
    observed = censored.reshape(-1) == 0
    if not observed.any().item():
        return predictions.sum() * 0.
    return loss(predictions[:, observed], targets.reshape(-1)[observed])


def sampled_validation(trainer, model):

    """Score the sampled validation path in the trainer's units.

    Parameters
    ----------
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    """
    return batch_mean(trainer.loaders.validation,
                      lambda candidate, batch: trainer.validation_loss(candidate(batch[0])[0], batch[1]),
                      trainer.device, trainer.loaders.scale)(model)


def joint_sampled(trainer, objective, name):
    """Build the single-stage sampled prediction fitting plan.

    Parameters
    ----------
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    objective : callable
        Objective callable used by the training step or loss calculation.
    name : str
        Registered component name.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    config, data = trainer.hyperparameters, trainer.loaders
    return (), (Stage(name, trainer.model, data.train, config["epochs"],
                      objective, trainer.optimization_strategy, trainer.fine_tuning_strategy,
                      partial(sampled_validation, trainer), config["early_stopping"],
                      config["checkpoint_warmup"]),)

"""Execute the similarity recipe."""

from functools import partial
from rulforge.core.training.stage import Stage
from rulforge.core.training.validation import batch_mean


def similarity_plan(trainer):

    """Build the similarity training stages.

    Parameters
    ----------
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    config, data = trainer.hyperparameters, trainer.loaders

    def objective(model, batch, loss):
        x, health, mask = batch
        prediction, labels, target, mask = model(x, mask=mask, return_context=True)
        extractor = getattr(model, "feature_extractor", None)
        if extractor is not None:
            health = extractor.patch_end_values(health)
        return loss(prediction, target, labels, health, mask)

    return (), (Stage("health_indicator", trainer.model, data.train, config["epochs"],
                      partial(objective, loss=trainer.pretraining_loss),
                      trainer.optimization_strategy, trainer.fine_tuning_strategy,
                      batch_mean(data.validation, partial(objective, loss=trainer.validation_loss),
                                 trainer.device)),)

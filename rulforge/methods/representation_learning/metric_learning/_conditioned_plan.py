"""Execute the koopman recipe."""

from rulforge.core.training.stage import Stage
from rulforge.components.generic.training.rolling_validation_stop import RollingValidationStop


def koopman_plan(trainer):
    """Build the koopman training stages.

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
    auxiliary = trainer.auxiliary_losses

    def objective(model, batch):
        reconstructed, target, _ = model.reconstruct(batch["x0"].float(), return_context=True)
        return trainer.pretraining_loss(reconstructed, target)

    def validate(model):
        def score(loader):
            total = 0.
            for batch in loader:
                batch = trainer._to_device(batch)
                reconstructed, target, latent = model.reconstruct(batch["x0"].float(), return_context=True)
                reconstruction = trainer.validation_loss(reconstructed, target)
                prediction, observable = 0, 0
                for step in range(1, model.params["horizon"] + 1):
                    latent = model.next_observables(latent)
                    expected, target = model.encode(batch["x{}".format(step)].float(), return_target=True)
                    observable += auxiliary["validation_observable"](latent, expected)
                    prediction += auxiliary["validation_prediction"](model.decode(latent), target)
                total += (prediction + reconstruction + observable).item()
            return total / len(loader)

        score(data.train[0])
        return score(data.validation[0])

    pretraining = Stage("reconstruction", trainer.model, data.train[0], config["epochs"], objective,
                        trainer.optimization_strategy, trainer.fine_tuning_strategy, validate,
                        stopping_policy=RollingValidationStop(config["early_stopping"]), restore_best=False)
    return (pretraining,), ()

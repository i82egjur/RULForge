"""Execute the recurrent recipe."""

from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.methods.representation_learning._sampled_plan import observed_loss, joint_sampled


def recurrent_plan(trainer):
    """Build the recurrent training stages.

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
    config = trainer.hyperparameters

    def objective(model, batch):
        inputs, y, censored = batch
        predictions, samples, target = model(inputs, return_target=True, n_samples=config["training_draws"])
        reconstruction = trainer.pretraining_loss(model.decode(samples[0], target), target)
        regression = observed_loss(trainer.regression_loss, predictions, y, censored)
        kl = trainer.auxiliary_losses["kl"](samples)
        return add_weighted_terms(regression, (config["kl_weight"], kl),
                                  (config["reconstruction_weight"], reconstruction))

    return joint_sampled(trainer, objective, "joint_reconstruction")

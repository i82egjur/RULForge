"""Execute the conditional recipe."""

from itertools import chain
from rulforge.core.training.stage import Stage
from rulforge.components.generic.training.standard import optimization
from rulforge.core.training.validation import batch_mean
from rulforge.methods.direct_regression.supervised import paired_regression_stage


def conditional_plan(trainer):

    """Build the conditional training stages.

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
    config, data, model = trainer.hyperparameters, trainer.loaders, trainer.model
    labeled, unlabeled = data.train
    freeze_encoder = config["training"]["freeze_labelled_encoder"]

    def reconstruct(candidate, inputs, sample, loss):
        output, mean, logvar, target = candidate.reconstruct(inputs, sample, return_target=True)
        return loss(output, target, mean, logvar)

    pretrain = Stage(
        "reconstruction", model, unlabeled, config["pretrain_epochs"],
        lambda candidate, x: reconstruct(candidate, x, True, trainer.pretraining_loss),
        optimization(config, weight_decay=config["weight_decay"], clip=1.),
        lambda candidate: chain(candidate.encoder_u.parameters(), candidate.decoder.parameters()),
        batch_mean(data.validation, lambda candidate, batch: reconstruct(
            candidate, batch[0], False, trainer.auxiliary_losses["pretraining_validation"]),
                   trainer.device, weighted=True), config["pretrain_patience"])

    def downstream():
        if model.encoder_l is not model.encoder_u:
            model.encoder_l.load_state_dict(model.encoder_u.state_dict())
            for parameter in model.encoder_u.parameters():
                parameter.requires_grad_(False)
        for parameter in model.decoder.parameters():
            parameter.requires_grad_(False)
        yield paired_regression_stage(
            trainer, labeled, data.validation,
            optimization(config, weight_decay=config["weight_decay"], clip=1.,
                         scheduler=config["training"].get("scheduler")),
            start_epoch=(lambda _: model.encoder_l.eval()) if freeze_encoder else None)

    return (pretrain,), downstream()

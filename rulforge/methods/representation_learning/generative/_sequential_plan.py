"""Execute the sequential recipe."""

import torch
from rulforge.core.inference.batches import collect_predictions
from rulforge.methods._prediction import gaussian_result
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.core.training.stage import Stage
from rulforge.methods.representation_learning.generative._labelled_and_unlabelled import LabelledAndUnlabelled


def sequential_forecast(model, loader, scale, device):
    def batch(candidate, x, y):
        output = candidate(x)
        return y[:, -1], (output["mu_p"][:, -1],), (output["mu"][:, -1, 0], output["std"][:, -1, 0])

    return collect_predictions(model, loader, scale, device, batch, gaussian_result)


def sequential_plan(trainer):
    """Build the sequential training stages.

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

    def objective(model, batch):
        x, y, auxiliary = batch
        result = model(x, y, return_target=True)
        if auxiliary is None or model.unsupervised is None:
            return trainer.regression_loss(result, y)
        decoded = model.forward_unsupervised(auxiliary, return_target=True)
        return add_weighted_terms(trainer.regression_loss(result, y),
                                  (config["lambda_u"], trainer.pretraining_loss(decoded, auxiliary)))

    def validate(model):
        prediction = sequential_forecast(model, data.validation, data.scale, trainer.device)
        return trainer.validation_loss(torch.as_tensor(prediction["distribution"]["mean"], dtype=torch.float64),
                                       torch.as_tensor(prediction["y_true"], dtype=torch.float64)).item()

    return (), (Stage("sequential_elbo", trainer.model, LabelledAndUnlabelled(*data.train), config["epochs"],
                      objective, trainer.optimization_strategy, trainer.fine_tuning_strategy,
                      validate, config["early_stopping"], schedule_before_stop=True),)

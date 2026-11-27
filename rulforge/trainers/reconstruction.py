"""Reconstruction stages with optional supervised readouts."""
from functools import partial
from itertools import chain

import torch

from rulforge.trainers.prediction import predict_batches
from rulforge.losses.structured import add_weighted_terms
from .base import Stage
from .strategies.optimization import optimization
from .supervised import batch_mean, paired_regression_stage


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
    trainer : rulforge.trainers.BaseTrainer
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
    trainer : rulforge.trainers.BaseTrainer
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


def recurrent_plan(trainer):
    """Build the recurrent training stages.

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
    config = trainer.hyperparameters

    def objective(model, batch):
        inputs, y, censored = batch
        predictions, samples, target = model(inputs, return_target=True, n_samples=config["training_draws"])
        reconstruction = trainer.pretraining_loss(model.decoder(samples[0]), target)
        regression = observed_loss(trainer.regression_loss, predictions, y, censored)
        kl = trainer.auxiliary_losses["kl"](samples)
        return add_weighted_terms(regression, (config["kl_weight"], kl),
                                  (config["reconstruction_weight"], reconstruction))

    return joint_sampled(trainer, objective, "joint_reconstruction")


def conditional_plan(trainer):

    """Build the conditional training stages.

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
    config, data, model = trainer.hyperparameters, trainer.loaders, trainer.model
    labeled, unlabeled = data.train
    corrected = config["training"]["builder"] == "corrected_cvae"

    def reconstruct(candidate, inputs, sample, loss):
        if corrected:
            output, mean, logvar, target = candidate.forward_vae(inputs, branch="u", sample=sample, return_target=True)
        else:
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
        model.encoder_l.load_state_dict(model.encoder_u.state_dict())
        yield paired_regression_stage(
            trainer, labeled, data.validation,
            optimization(config, weight_decay=config["weight_decay"], clip=1.,
                         scheduler=config["training"].get("scheduler")),
            start_epoch=None if corrected else lambda _: model.encoder_l.eval())

    return (pretrain,), downstream()


class LabelledAndUnlabelled:
    """Iterate labelled and unlabelled sequence batches together.

    Parameters
    ----------
    labelled : iterable
        Data on the corresponding labelled or unlabelled training path.
    unlabelled : iterable
        Data on the corresponding labelled or unlabelled training path.
    """
    def __init__(self, labelled, unlabelled):
        """See the class documentation for initialization parameters."""
        self.labelled, self.unlabelled = labelled, unlabelled

    def __iter__(self):
        """Iterate over the configured batches or observations."""
        unlabelled = iter(self.unlabelled) if self.unlabelled is not None else None
        for x, y in self.labelled:
            if unlabelled is None:
                yield x, y, None
                continue
            try:
                auxiliary = next(unlabelled)
            except StopIteration:
                unlabelled = iter(self.unlabelled)
                auxiliary = next(unlabelled)
            yield x, y, auxiliary[0] if isinstance(auxiliary, (tuple, list)) else auxiliary


def sequential_plan(trainer):
    """Build the sequential training stages.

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

    def objective(model, batch):
        x, y, auxiliary = batch
        result = model(x, y, return_target=True)
        if auxiliary is None:
            return trainer.regression_loss(result, y)
        decoded = model.forward_unsupervised(auxiliary, return_target=True)
        return add_weighted_terms(trainer.regression_loss(result, y),
                                  (config["lambda_u"], trainer.pretraining_loss(decoded, auxiliary)))

    def validate(model):
        prediction = predict_batches(trainer.model_name, model, data.validation, data.scale, trainer.device)
        return trainer.validation_loss(torch.as_tensor(prediction["distribution"]["mean"], dtype=torch.float64),
                                       torch.as_tensor(prediction["y_true"], dtype=torch.float64)).item()

    return (), (Stage("sequential_elbo", trainer.model, LabelledAndUnlabelled(*data.train), config["epochs"],
                      objective, trainer.optimization_strategy, trainer.fine_tuning_strategy,
                      validate, config["early_stopping"], schedule_before_stop=True),)


def similarity_plan(trainer):

    """Build the similarity training stages.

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

    def objective(model, batch, loss):
        x, health, mask = batch
        prediction, labels, target, mask = model(x, mask=mask, return_context=True)
        if model.feature_extractor is not None:
            health = model.feature_extractor.patch_end_values(health)
        return loss(prediction, target, labels, health, mask)

    return (), (Stage("health_indicator", trainer.model, data.train, config["epochs"],
                      partial(objective, loss=trainer.pretraining_loss),
                      trainer.optimization_strategy, trainer.fine_tuning_strategy,
                      batch_mean(data.validation, partial(objective, loss=trainer.validation_loss),
                                 trainer.device)),)


class RollingValidationStop:
    """The KIDM preset compares to the preceding patience-sized score window.

    Parameters
    ----------
    window : int
        Number of prior validation scores in the rolling stopping window.
    """
    def __init__(self, window):
        """See the class documentation for initialization parameters."""
        self.window, self.scores, self.stale = window, [], 0

    def __call__(self, score):
        """Check whether the new score exceeds the preceding validation window.

        Parameters
        ----------
        score : float
            Validation score, with smaller values indicating improvement.

        Returns
        -------
        bool
            Result for the requested option.
        """
        if self.window < 1:
            return False
        if len(self.scores) == self.window:
            self.stale = self.stale + 1 if score > min(self.scores) else 0
            if self.stale > self.window:
                return True
            self.scores.pop(0)
        self.scores.append(score)
        return False


def koopman_plan(trainer):
    """Build the koopman training stages.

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


def window_reconstruction_plan(trainer):
    """Reconstruct unlabelled windows before fitting the shared RUL encoder.

    Parameters
    ----------
    trainer : BaseTrainer
        Assembled point or Gaussian predictor with unlabelled batches and a
        window decoder.

    Returns
    -------
    tuple
        Reconstruction stages and the existing supervised stages.
    """
    from rulforge.architectures.compositions import EncodedRegressor
    from .supervised import supervised_plan

    config, model = trainer.hyperparameters, trainer.model
    decoder = trainer.pretraining_components
    extractor = model._modules.get("feature_extractor")
    autoencoder = EncodedRegressor(trainer.encoder, decoder, extractor)

    def objective(candidate, windows):
        reconstruction, target = candidate(windows, return_input=True)
        if reconstruction.shape != target.shape:
            raise ValueError("Reconstruction decoder returned {}, expected {}".format(
                tuple(reconstruction.shape), tuple(target.shape)))
        return trainer.pretraining_loss(reconstruction, target)

    prepare = Stage("reconstruction", autoencoder, trainer.loaders.pretraining,
                    config["pretrain_epochs"], objective,
                    optimization(config, lr="pretrain_lr",
                                 weight_decay=config["pretrain_weight_decay"]),
                    trainer.pretraining_parameter_selection)
    return (prepare,), supervised_plan(trainer)[1]

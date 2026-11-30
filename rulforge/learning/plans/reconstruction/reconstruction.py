"""Reconstruction stages with optional supervised readouts."""

import torch
from functools import partial
from itertools import chain
from rulforge.inference.prediction.prediction import predict_batches
from rulforge.losses.pretraining.composite import add_weighted_terms
from rulforge.training.stage import Stage
from .components.rolling_validation_stop import RollingValidationStop
from rulforge.training.strategies.optimization.standard import optimization
from ..supervised import batch_mean, paired_regression_stage
from .components.labelled_and_unlabelled import LabelledAndUnlabelled


class ReconstructionPlan:
    @staticmethod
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

    @staticmethod
    def sampled_validation(trainer, model):

        """Score the sampled validation path in the trainer's units.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
            Configured trainer supplying model, data, losses and optimization
            settings.
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        """
        return batch_mean(trainer.loaders.validation,
                          lambda candidate, batch: trainer.validation_loss(candidate(batch[0])[0], batch[1]),
                          trainer.device, trainer.loaders.scale)(model)

    @staticmethod
    def joint_sampled(trainer, objective, name):
        """Build the single-stage sampled prediction fitting plan.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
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
                          partial(ReconstructionPlan.sampled_validation, trainer), config["early_stopping"],
                          config["checkpoint_warmup"]),)

    @staticmethod
    def recurrent_plan(trainer):
        """Build the recurrent training stages.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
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
            regression = ReconstructionPlan.observed_loss(trainer.regression_loss, predictions, y, censored)
            kl = trainer.auxiliary_losses["kl"](samples)
            return add_weighted_terms(regression, (config["kl_weight"], kl),
                                      (config["reconstruction_weight"], reconstruction))

        return ReconstructionPlan.joint_sampled(trainer, objective, "joint_reconstruction")

    @staticmethod
    def conditional_plan(trainer):

        """Build the conditional training stages.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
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
            yield paired_regression_stage(
                trainer, labeled, data.validation,
                optimization(config, weight_decay=config["weight_decay"], clip=1.,
                             scheduler=config["training"].get("scheduler")),
                start_epoch=(lambda _: model.encoder_l.eval()) if freeze_encoder else None)

        return (pretrain,), downstream()

    @staticmethod
    def sequential_plan(trainer):
        """Build the sequential training stages.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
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
            prediction = predict_batches(trainer.model_name, model, data.validation, data.scale, trainer.device)
            return trainer.validation_loss(torch.as_tensor(prediction["distribution"]["mean"], dtype=torch.float64),
                                           torch.as_tensor(prediction["y_true"], dtype=torch.float64)).item()

        return (), (Stage("sequential_elbo", trainer.model, LabelledAndUnlabelled(*data.train), config["epochs"],
                          objective, trainer.optimization_strategy, trainer.fine_tuning_strategy,
                          validate, config["early_stopping"], schedule_before_stop=True),)

    @staticmethod
    def similarity_plan(trainer):

        """Build the similarity training stages.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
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

    @staticmethod
    def koopman_plan(trainer):
        """Build the koopman training stages.

        Parameters
        ----------
        trainer : rulforge.training.BaseTrainer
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

    @staticmethod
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
        from rulforge.models.encoded_regressor import EncodedRegressor
        from ..supervised import supervised_plan

        config, model = trainer.hyperparameters, trainer.model
        decoder = trainer.pretraining_components
        extractor = model._modules.get("feature_extractor")
        encoder = getattr(trainer.encoder, "backbone", trainer.encoder)
        autoencoder = EncodedRegressor(encoder, decoder, extractor)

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


observed_loss = ReconstructionPlan.observed_loss
sampled_validation = ReconstructionPlan.sampled_validation
joint_sampled = ReconstructionPlan.joint_sampled
recurrent_plan = ReconstructionPlan.recurrent_plan
conditional_plan = ReconstructionPlan.conditional_plan
sequential_plan = ReconstructionPlan.sequential_plan
similarity_plan = ReconstructionPlan.similarity_plan
koopman_plan = ReconstructionPlan.koopman_plan
window_reconstruction_plan = ReconstructionPlan.window_reconstruction_plan

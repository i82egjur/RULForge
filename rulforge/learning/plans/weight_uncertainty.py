"""Supervised stages for conditional-Gaussian weight uncertainty models."""
from rulforge.losses.registry import stage_loss
from rulforge.core.tensors import RULTargets
from rulforge.training.stage import Stage
from rulforge.training.strategies.optimization.standard import optimization
from .supervised import batch_mean


class GaussianPlan:
    @staticmethod
    def gaussian_plan(trainer):
        """Build Gaussian fit, optional mean pretraining and independent member stages.

        Parameters
        ----------
        trainer : BaseTrainer
            Experiment containing prepared data, model and training configuration.

        Returns
        -------
        tuple of tuple of Stage
            Deterministic preparation stages and supervised fitting stages.
        """
        config = trainer.hyperparameters
        settings = config["bayesrul"]
        model = trainer.model
        data = trainer.loaders
        criterion = trainer.regression_loss
        method = settings["method"]
        valid = data.validation
        epochs, patience = config["epochs"], config["early_stopping"]
        train_count = len(data.train.dataset)

        def nll(candidate, batch):
            x, y = batch
            return criterion(*candidate(x), y)

        preparation = ()
        validation_loss = nll
        objective = nll
        if method == "mcd":
            def validation_loss(candidate, batch):
                x, y = batch
                loc, sigma = candidate.predict_conditionals(x, config["inference"]["draws"])
                targets = y.reshape_as(loc[0]).expand_as(loc).contiguous()
                return criterion(loc, sigma, targets)

        if method in ("lrt", "fo", "rad"):
            posterior = settings["posterior"]
            time, features = model.input_shape
            elements = time * features
            divisor = elements if posterior["normalization"] == "input_elements" else 1
            elbo = stage_loss(config, "elbo", trainer.device, dataset_size=train_count, input_elements=divisor)

            def variational_objective(candidate, batch, draws, validation):
                x, y = batch
                x = candidate.prepare_input(x)
                sampled_kl = method == "rad" and posterior["radial_kl"] == "monte_carlo"
                nll_sum = kl_sum = 0.
                for _ in range(draws):
                    output = candidate(x, sampling="weights" if validation else None, extracted=True)
                    nll_sum = nll_sum + criterion(*output, y)
                    if sampled_kl:
                        kl_sum = kl_sum + candidate.kl_loss("monte_carlo")
                kl = kl_sum / draws if sampled_kl else candidate.kl_loss()
                return elbo(nll_sum / draws, kl)

            def objective(candidate, batch):
                return variational_objective(candidate, batch, posterior["training_draws"], False)

            def validation_loss(candidate, batch):
                return variational_objective(candidate, batch, config["inference"]["draws"], True)

            if posterior["pretrain_epochs"]:
                mse = stage_loss(config, "mean_pretraining", trainer.device)

                def mean_loss(candidate, batch):
                    x, y = batch
                    loc, _ = candidate(x, sampling="mean")
                    return mse(*RULTargets.paired_vectors(loc, y))

                def mean_parameters(candidate):
                    return [p for name, p in candidate.named_parameters()
                            if p.requires_grad and not name.endswith(".rho")]

                prepare_optimizer = optimization(posterior, lr="pretrain_lr",
                                                 weight_decay=posterior["pretrain_weight_decay"])
                validation = batch_mean(valid, mean_loss, trainer.device, weighted=True) if valid is not None else None
                preparation = (Stage("deterministic_pretraining", model, data.train,
                                     posterior["pretrain_epochs"], mean_loss, prepare_optimizer,
                                     mean_parameters, validation),)

        validate = (batch_mean(valid, validation_loss, trainer.device, weighted=True)
                    if valid is not None else None)
        if method == "de":
            def member_stage(index, module, seed):
                def seed_first_epoch(epoch):
                    if epoch == 1:
                        trainer.seed(seed)
                return Stage("member_{:03d}".format(index), module, data.train, epochs, objective,
                             trainer.optimization_strategy, trainer.fine_tuning_strategy,
                             validate, patience, start_epoch=seed_first_epoch, release_to_cpu=True)
            return preparation, tuple(member_stage(i, module, seed)
                                      for i, (module, seed) in enumerate(zip(model.members, model.seeds)))
        return preparation, (Stage("gaussian_regression", model, data.train, epochs, objective,
                                   trainer.optimization_strategy, trainer.fine_tuning_strategy,
                                   validate, patience),)


gaussian_plan = GaussianPlan.gaussian_plan

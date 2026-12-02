"""Supervised stages for conditional-Gaussian weight uncertainty models."""
from rulforge.components._loss_registry import stage_loss
from rulforge.core.tensors import RULTargets
from rulforge.core.training.stage import Stage
from rulforge.components.generic.training.standard import optimization
from rulforge.core.training.validation import batch_mean


def gaussian_plan(trainer):
    """Build Gaussian regression and optional posterior mean pretraining.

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

    preparation = ()
    objective = validation_loss = gaussian_nll_objective(criterion)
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
        elbo = stage_loss(config, "elbo", trainer.device, dataset_size=len(data.train.dataset), input_elements=divisor)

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
    return preparation, (Stage("gaussian_regression", model, data.train, epochs, objective,
                               trainer.optimization_strategy, trainer.fine_tuning_strategy,
                               validate, patience),)


def gaussian_nll_objective(criterion):
    """Use the supervised criterion on the model's native Gaussian columns."""
    def loss(model, batch):
        x, y = batch
        return criterion(*model(x), y)
    return loss

"""Fit explicit latent transitions, optionally alongside downstream RUL."""
from rulforge.losses.pretraining.composite import add_weighted_terms
from .reconstruction.reconstruction import joint_sampled, observed_loss


class DynamicsPlan:
    @staticmethod
    def dynamics_plan(trainer):
        """Build the dynamics training stages.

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
            xi, xj, yi, _, censored = batch
            result = model.forward_pair(xi, xj, n_samples=config["training_draws"])
            regression = observed_loss(trainer.regression_loss, result["yi_pred"], yi, censored)
            consistency = trainer.pretraining_loss(result["mu_j"], result["zj_mean"])
            kl_loss = trainer.auxiliary_losses["kl"]
            kl = .5 * (kl_loss(result["mu_i"], result["sigma_i"]) + kl_loss(result["mu_j"], result["sigma_j"]))
            return add_weighted_terms(regression, (config["kl_weight"], kl),
                                      (config["koopman_weight"], consistency))

        return joint_sampled(trainer, objective, "latent_transition")


dynamics_plan = DynamicsPlan.dynamics_plan

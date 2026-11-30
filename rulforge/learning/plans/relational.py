"""Training on paired observations and other relations."""
from functools import partial

import numpy as np
import torch

from rulforge.training.validation import point_validation_score
from rulforge.losses.pretraining.composite import add_weighted_terms
from rulforge.core.tensors import RULTargets
from rulforge.training.stage import Stage
from rulforge.training.strategies.optimization.coordinated import Coordinated
from rulforge.training.strategies.optimization.standard import optimization
from .supervised import paired_regression_stage, point


class RelationalPlan:
    @staticmethod
    def siamese_plan(trainer):
        """Build the siamese training stages.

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
            (left, right), (y_left, y_right, _) = batch
            return loss(*model(left, right), y_left.view(-1), y_right.view(-1))

        def validate(model):
            total = sum(objective(model, trainer._to_device(batch), trainer.validation_loss).item() *
                        batch[0][0].size(0) for batch in data.validation)
            return total / len(data.validation.dataset)

        return (), (Stage("paired_regression", trainer.model, data.train, config["epochs"],
                          partial(objective, loss=trainer.pretraining_loss), trainer.optimization_strategy,
                          trainer.fine_tuning_strategy, validate, config["early_stopping"],
                          schedule_before_stop=True, initial_score=9999.),)

    @staticmethod
    def contrastive_plan(trainer):
        """Build the contrastive training stages.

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
        from rulforge.training.strategies.fine_tuning import FINE_TUNING
        from rulforge.models.encoded_regressor import EncodedRegressor

        config, data, model = trainer.hyperparameters, trainer.loaders, trainer.model
        supervised, pairs = data.train
        val_supervised, val_pairs = data.validation
        projector, readout_factory = trainer.pretraining_components
        representation = EncodedRegressor(model.encoder, projector, getattr(model, "feature_extractor", None))

        def relation(candidate, batch, criterion):
            left, right, labels = batch
            return criterion(candidate(left), candidate(right), labels)

        def validate_pair(candidate):
            total = 0.
            for left, right, y in val_pairs:
                total += relation(candidate, trainer._to_device((left, right, y.float())),
                                  trainer.auxiliary_losses["pretraining_validation"]).item() * left.size(0)
            return total / len(val_pairs.dataset)

        def validate_readout(candidate):
            predictions, targets = [], []
            # The original encoder stays in its current mode during readout validation.
            for x, y in val_supervised:
                predictions.append((candidate(x.to(trainer.device)).view(-1).cpu() * data.scale).numpy())
                targets.append((y.cpu().float() * data.scale).numpy())
            return trainer.validation_loss(torch.from_numpy(np.concatenate(predictions)),
                                           torch.from_numpy(np.concatenate(targets))).item()

        pretraining = Stage("contrastive_views", representation, pairs, config["pretrain_epochs"],
                            partial(relation, criterion=trainer.pretraining_loss), optimization(config),
                            trainer.pretraining_parameter_selection, validate_pair, config["pretrain_patience"])

        def downstream():
            for parameter in projector.parameters():
                parameter.requires_grad_(False)
            if readout_factory is not None:
                model.reg_head.load_state_dict(readout_factory().state_dict())
            policy = FINE_TUNING[config["training"]["fine_tuning"]](model.encoder, model.reg_head,
                                                                   config["unfreeze_epoch"])
            yield Stage("regression", model, supervised, config["epochs"],
                        lambda candidate, batch: trainer.regression_loss(candidate(batch[0]).view(-1), batch[1].float()),
                        trainer.optimization_strategy, policy, validate_readout, config["early_stopping"],
                        schedule_before_stop=True, start_epoch=policy.start_epoch, validation_mode=policy.validate,
                        checkpoint_model=model.reg_head, clip_parameters=model.reg_head.parameters)

        return (pretraining,), downstream()

    @staticmethod
    @torch.no_grad()
    def get_optimal_params(model):
        """Snapshot the model's parameter values for regularization.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        """
        return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @staticmethod
    def infinite_loader(loader):
        """Cycle through a loader by creating a new iterator each pass.

        Parameters
        ----------
        loader : iterable or None
            Batches matching the model's sampling contract.
        """
        while True:
            for batch in loader:
                yield batch

    @staticmethod
    def ensure_unit_scale(t, max_rul):
        """Keep values in the unit range or divide by the RUL scale.

        Parameters
        ----------
        t : torch.Tensor
            Values that may still be expressed in dataset RUL units.
        max_rul : float or None
            RUL scale or cap in dataset units, according to the component.
        """
        if t.dtype != torch.float32 and t.dtype != torch.float64:
            t = t.float()
        hi = t.abs().max().item()
        if hi <= 1.05:  # ya está normalizado
            return t
        else:
            return t / float(max_rul)

    @staticmethod
    def normalize_fisher_(fisher):
        """Divide Fisher estimates in place by their global mean.

        Parameters
        ----------
        fisher : mapping
            Diagonal Fisher tensors keyed by parameter name.
        """
        with torch.no_grad():
            means = [v.mean() for v in fisher.values() if v.numel() > 0]
            gm = torch.mean(torch.stack(means)) if len(means) > 0 else None
            if gm is not None and gm > 0:
                for n in fisher:
                    fisher[n] /= gm

    @staticmethod
    def compute_fisher(model, dataloader, device, objective):
        """Estimate a diagonal Fisher statistic from batch gradients.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        dataloader : iterable
            Batches containing floating training data and targets used to estimate
            the Fisher diagonal.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.
        objective : callable
            Objective callable used by the training step or loss calculation.
        """
        model.eval()
        fisher = {n: torch.zeros_like(p, device=device)
                  for n, p in model.named_parameters() if p.requires_grad}
        total = 0
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device).view(-1)
            model.zero_grad()
            pred = model(x).view(-1)
            objective(pred, y)

            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.detach().pow(2)
            total += y.numel()

        for n in fisher:
            fisher[n] /= max(total, 1)
        RelationalPlan.normalize_fisher_(fisher)  # <<< IMPORTANTE
        return fisher

    @staticmethod
    def enhanced_plan(trainer):

        """Build the enhanced training stages.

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
        anchors, pairs = data.train
        val_anchors, _ = data.validation
        auxiliary = trainer.auxiliary_losses

        def point_loss(candidate, batch):
            x, y = batch
            return auxiliary["pretraining"](candidate(x).view(-1), y.view(-1))

        def validation(criterion):
            return lambda candidate: point_validation_score(candidate, val_anchors, 1., trainer.device,
                                                            criterion=criterion)

        before = Stage("anchor_regression", model, anchors, config["pretrain_epochs"], point_loss,
                       optimization(config, clip=config["max_grad_norm"]), trainer.fine_tuning_strategy,
                       validation(auxiliary["pretraining_validation"]), config["pretrain_patience"])

        def downstream():
            optimum = RelationalPlan.get_optimal_params(model)
            fisher = RelationalPlan.compute_fisher(model, anchors, trainer.device, auxiliary["fisher"])
            anchor_batches = RelationalPlan.infinite_loader(anchors)
            ewc_weight = None

            def objective(candidate, batch):
                nonlocal ewc_weight
                xi, xj, delta = batch
                x, y = trainer._to_device(next(anchor_batches))
                delta = RelationalPlan.ensure_unit_scale(delta.view(-1), data.scale)
                y = RelationalPlan.ensure_unit_scale(y.view(-1), data.scale)
                pair = trainer.pretraining_loss(candidate(xi).view(-1) - candidate(xj).view(-1), delta)
                anchor = trainer.regression_loss(candidate(x).view(-1), y)
                if ewc_weight is None:
                    scale = torch.cat([value.view(-1) for value in fisher.values()]).mean().item()
                    ewc_weight = np.clip(config["target_ratio"] * (pair.item() + config["alpha_A"] * anchor.item()) /
                                         (scale + 1e-12), *config["ewc_clip"])
                penalty = auxiliary["regularization"](candidate.named_parameters(), fisher, optimum, ewc_weight)
                return add_weighted_terms(pair, (config["alpha_A"], anchor), (1, penalty))

            yield Stage("pair_refinement", model, pairs, config["epochs"], objective,
                        optimization(config, lr="regression_lr", clip=config["max_grad_norm"]),
                        trainer.fine_tuning_strategy, validation(trainer.validation_loss), config["early_stopping"])

        return (before,), downstream()

    @staticmethod
    def stochastic_temporal_plan(trainer):
        """Build the stochastic temporal training stages.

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
        from itertools import chain

        from rulforge.data.sampling.temporal_loss import build_within_trajectory_pairs
        from rulforge.training.strategies.fine_tuning import FINE_TUNING
        from rulforge.training.strategies.optimization.standard import Standard

        config, data, model = trainer.hyperparameters, trainer.loaders, trainer.model
        supervised, temporal = data.train
        val_supervised, val_temporal = data.validation
        pretrain_validation = trainer.auxiliary_losses["pretraining_validation"]
        limits = config["temporal_objective"]

        def temporal_loss(encoder, batch, criterion):
            x, y, _, _, ids = batch
            mean, diffusion = encoder(x)
            i, j, gaps = build_within_trajectory_pairs(y.reshape(-1).to(dtype=mean.dtype), ids.reshape(-1),
                                                      min_delta=limits["min_delta"], max_delta=limits["max_delta"])
            if i.numel() == 1:
                i, j, gaps = i[:0], j[:0], gaps[:0]
            if i.numel() > limits["max_pairs"]:
                indices = torch.randperm(i.numel(), device=i.device)[:limits["max_pairs"]]
                i, j, gaps = i[indices], j[indices], gaps[indices]
            return criterion(mean, diffusion, i, j, gaps)

        def validate_temporal(encoder):
            pretrain_validation.load_state_dict(trainer.pretraining_loss.state_dict())
            total, count = 0., 0
            for batch in val_temporal:
                size = len(batch[0])
                total += temporal_loss(encoder, trainer._to_device(batch), pretrain_validation).item() * size
                count += size
            if not count:
                raise ValueError("Temporal validation loader is empty")
            return total / count

        def parameters(encoder):
            for parameter in encoder.parameters():
                parameter.requires_grad_(True)
            return chain(encoder.parameters(), trainer.pretraining_loss.parameters())

        before = Stage("stochastic_temporal", model.encoder, temporal, config["pretrain_epochs"],
                       partial(temporal_loss, criterion=trainer.pretraining_loss),
                       optimization(config, lr="pretrain_lr", weight_decay=config["pretrain_weight_decay"]),
                       parameters, validate_temporal, config["pretrain_patience"])

        def regression(candidate, batch):
            x, y = batch
            y = y.float().view(-1)
            return trainer.regression_loss(*candidate(x, 1. - y), y)

        def validate_readout(candidate):
            total, count = 0., 0
            for x, y in val_supervised:
                y = y.to(trainer.device).float().view(-1)
                mean, std = candidate(x.to(trainer.device))
                total += trainer.validation_loss(mean.reshape(-1), std.reshape(-1), y) * data.scale
                count += y.numel()
            return (total / count).item()

        def downstream():
            if next(iter(supervised), None) is None:
                raise ValueError("Temporal readout requires labelled windows")
            model.reg_head.load_state_dict(trainer.pretraining_components().state_dict())
            policy = FINE_TUNING[config["training"]["fine_tuning"]](model.encoder, model.reg_head, config)
            readout = optimization(config, weight_decay=config["weight_decay"], scheduler="plateau")
            encoder = optimization(config, lr="encoder_lr", weight_decay=config["weight_decay"])
            coordinated = Coordinated(readout, encoder,
                                                                           config["max_grad_norm"])
            optimizers, scheduler = coordinated.configure((model.reg_head.parameters(), model.encoder.parameters()))
            policy.optimizers = optimizers.optimizers
            strategy = Standard(lambda _: optimizers, lambda _: scheduler, clip=coordinated.clip)
            yield Stage("probabilistic_readout", model, supervised, config["epochs"], regression,
                        strategy, lambda candidate: list(candidate.parameters()), validate_readout,
                        config["early_stopping"], schedule_before_stop=True, start_epoch=policy.start_epoch)

        return (before,), downstream()


# ---------- fisher (corrigido) ----------


siamese_plan = RelationalPlan.siamese_plan
contrastive_plan = RelationalPlan.contrastive_plan
get_optimal_params = RelationalPlan.get_optimal_params
infinite_loader = RelationalPlan.infinite_loader
ensure_unit_scale = RelationalPlan.ensure_unit_scale
normalize_fisher_ = RelationalPlan.normalize_fisher_
compute_fisher = RelationalPlan.compute_fisher
enhanced_plan = RelationalPlan.enhanced_plan
stochastic_temporal_plan = RelationalPlan.stochastic_temporal_plan

"""Training on paired observations and other relations."""
from functools import partial

import numpy as np
import torch

from rulforge.trainers.prediction import point_validation_score
from rulforge.losses.structured import add_weighted_terms
from rulforge.trainers._state import paired_vectors
from .base import Stage
from .strategies.optimization import Coordinated, optimization
from .supervised import paired_regression_stage, point


def siamese_plan(trainer):
    """Build the siamese training stages.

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


def legacy_temporal_plan(trainer):

    """Build the legacy temporal training stages.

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
    supervised, pairs = data.train
    val_supervised, val_pairs = data.validation

    def relation(encoder, batch, loss):
        a, b, delta = batch
        return loss(encoder(a).unsqueeze(0), encoder(b).unsqueeze(0), delta)

    def validate(encoder):
        total, count = 0., 0
        for batch in val_pairs:
            size = batch[-1].numel()
            total += relation(encoder, trainer._to_device(batch),
                              trainer.auxiliary_losses["pretraining_validation"]).item() * size
            count += size
        return total / count

    before = Stage("temporal_pairs", model.encoder, pairs, config["pretrain_epochs"],
                   partial(relation, loss=trainer.pretraining_loss),
                   optimization(config, weight_decay=config["pretrain_weight_decay"]),
                   trainer.pretraining_parameter_selection, validate, config["pretrain_patience"])
    after = paired_regression_stage(trainer, supervised, val_supervised, trainer.optimization_strategy,
                                    start_epoch=lambda _: model.encoder.eval())
    return (before,), (after,)


def contrastive_plan(trainer):
    """Build the contrastive training stages.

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
    from .strategies.fine_tuning import FINE_TUNING

    config, data, model = trainer.hyperparameters, trainer.loaders, trainer.model
    supervised, pairs = data.train
    val_supervised, val_pairs = data.validation
    projector, readout_factory = trainer.pretraining_components
    representation = torch.nn.Sequential(model.encoder, projector)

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
        model.reg_head.load_state_dict(readout_factory().state_dict())
        policy = FINE_TUNING[config["training"]["fine_tuning"]](model.encoder, model.reg_head,
                                                               config["unfreeze_epoch"])
        yield Stage("regression", model, supervised, config["epochs"],
                    lambda candidate, batch: trainer.regression_loss(candidate(batch[0]).view(-1), batch[1].float()),
                    trainer.optimization_strategy, policy, validate_readout, config["early_stopping"],
                    schedule_before_stop=True, start_epoch=policy.start_epoch, validation_mode=policy.validate,
                    checkpoint_model=model.reg_head, clip_parameters=model.reg_head.parameters)

    return (pretraining,), downstream()


@torch.no_grad()
def get_optimal_params(model):
    """Snapshot the model's parameter values for regularization.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    """
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}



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

# ---------- fisher (corrigido) ----------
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
    normalize_fisher_(fisher)  # <<< IMPORTANTE
    return fisher


def enhanced_plan(trainer):

    """Build the enhanced training stages.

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
        optimum = get_optimal_params(model)
        fisher = compute_fisher(model, anchors, trainer.device, auxiliary["fisher"])
        anchor_batches = infinite_loader(anchors)
        ewc_weight = None

        def objective(candidate, batch):
            nonlocal ewc_weight
            xi, xj, delta = batch
            x, y = trainer._to_device(next(anchor_batches))
            delta = ensure_unit_scale(delta.view(-1), data.scale)
            y = ensure_unit_scale(y.view(-1), data.scale)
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


def stochastic_temporal_plan(trainer):
    """Build the stochastic temporal training stages.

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
    from itertools import chain

    from rulforge.trainers.strategies.sampling.temporal_loss import build_within_trajectory_pairs
    from .strategies.fine_tuning import FINE_TUNING
    from .strategies.optimization import Standard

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


def ranking_plan(trainer):
    """Build the ranking training stages.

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
    from copy import deepcopy

    from rulforge.trainers.strategies.sampling.new_proposal import build_tuplets_stratified
    from .strategies.fine_tuning import FINE_TUNING

    config, data, model = trainer.hyperparameters, trainer.loaders, trainer.model
    pairs, supervised = data.train
    val_pairs, val_supervised = data.validation
    losses, settings = trainer.auxiliary_losses, config["ranking_pairs"]
    patience = config["early_stopping"]

    def validate(candidate):
        return point_validation_score(candidate, val_supervised, data.scale, trainer.device,
                                      criterion=trainer.validation_loss)

    def regression(candidate, batch, criterion):
        return criterion(*paired_vectors(point(candidate, batch[0]), batch[1]))

    before = Stage("initial_regression", model, supervised, config["epochs"],
                   partial(regression, criterion=trainer.regression_loss),
                   optimization(config, optimizer="rmsprop", weight_decay=config["weight_decay"]),
                   trainer.fine_tuning_strategy, validate, patience)

    def rows(scores, ages, ids):
        groups = build_tuplets_stratified(settings["size"], ids,
                                          torch.arange(len(scores), device=scores.device),
                                          ages, n_tuplets=settings["count"])
        return [sample for group in groups for sample in group]

    def preparation():
        from rulforge.trainers._state import snapshot_state

        first_epoch = len(trainer.history)
        yield before
        initial = snapshot_state(model)
        initial_score = min(row["validation"] for row in trainer.history[first_epoch:])
        trainer._stage_state["ranking_warmup"] = (initial, initial_score)
        ranking = trainer.pretraining_components().to(trainer.device)
        teacher = deepcopy(model).eval()
        calls = 0

        def transport(left, right):
            nonlocal calls
            calls += 1
            return losses["transport"](left, right)

        def objective(candidate, batch):
            x, ages, ids, _, observed = batch
            prepared = candidate.encoder.prepare_input(x)
            scores, _ = candidate(prepared, extracted=True)
            # Preserve the original dropout draws before selecting tuplets.
            candidate.encoder(prepared, extracted=True)
            scores = scores.squeeze(-1)
            with torch.no_grad():
                targets, _ = teacher(prepared, extracted=True)
            return trainer.pretraining_loss(scores, ages, rows(scores, ages, ids), targets, ids,
                                            observed, transport)

        def validate_rank(candidate):
            total = 0.
            for x, ages, ids, *_ in val_pairs:
                x, ages, ids = trainer._to_device((x, ages.float(), ids))
                scores, _ = candidate(x)
                total += losses["pretraining_validation"](scores, ages, rows(scores, ages, ids)).item()
            return total / len(val_pairs)

        yield Stage("ordinal_pretraining", ranking, pairs, config["pretrain_epochs"], objective,
                    optimization(config), trainer.fine_tuning_strategy, validate_rank, patience)
        model.sinkhorn_evaluations = calls

    def downstream():
        if "ranking_warmup" not in trainer._stage_state:
            raise ValueError("Run proposal pretraining before fine-tuning")
        initial, initial_score = trainer._stage_state["ranking_warmup"]
        first_epoch = len(trainer.history)
        milestones = config["training"]["unfreeze"]
        schedule = [(getattr(model.encoder, name), epoch) for name, epoch in milestones.items()]
        policy = FINE_TUNING["progressive"](model.encoder, schedule)
        yield Stage("fine_tuning", model, supervised, config["finetune_epochs"],
                    partial(regression, criterion=losses["finetuning"]),
                    optimization(config, weight_decay=config["weight_decay"]), policy, validate, patience,
                    start_epoch=policy.start_epoch)
        score = min(row["validation"] for row in trainer.history[first_epoch:])
        if score > initial_score:
            model.load_state_dict(initial)
        del trainer._stage_state["ranking_warmup"]

    return preparation(), downstream()

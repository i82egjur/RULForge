"""Train the existing temporal diffusion research configuration."""

from functools import partial

import torch

from rulforge.components._registry import build_encoder, build_regressor, require_output
from rulforge.components.direct_regression.diffusion import DiffusionRegressor
from rulforge.components.generic.encoder_readout import _with_encoder_readout
from rulforge.data.sampling.loader_partitions import LoaderPartitions
from rulforge.core.training.stage import Stage
from tools.optimizer_sequence import OptimizerSequence
from rulforge.components.generic.training.standard import optimization

from tools._temporal_data import build_within_trajectory_pairs, preprocess_temporal_loss


def temporal_sampling(config):
    def sample(partitions):
        if isinstance(partitions, LoaderPartitions):
            return partitions
        if partitions.training_censored is not None:
            raise ValueError("Supply outcome-hidden trajectories through the unlabelled stream")
        test_x, test_y = partitions.test
        test_x = [run[-1:] if len(labels) == 1 else run for run, labels in zip(test_x, test_y)]
        unlabelled = () if partitions.pretraining is None else partitions.pretraining
        return LoaderPartitions(*preprocess_temporal_loss(
            *partitions.train, *partitions.validation, test_x, test_y,
            batch_size=config["batch_size"], unlabelled=unlabelled))

    return sample


def initialize_temporal_model(config, data, device, feature_extractor):
    sample = next(iter(data.train[0]))[0]
    selections = config["architectures"]
    encoder = build_encoder(selections["encoder"], input_dim=sample.shape[-1], seq_len=None,
                            feature_extractor=feature_extractor,
                            defaults=("diffusion_lstm", config["architecture"]["encoder"])).to(device)
    encoder = _with_encoder_readout(encoder, selections.get("projector", "original")).to(device)
    require_output(encoder, "diffusion")

    def head():
        return build_regressor(selections["regressor"], input_kind="diffusion",
                               prediction_kind="normal", input_dim=encoder.output_size)

    state = torch.get_rng_state()
    try:
        model = DiffusionRegressor(encoder, head())
    finally:
        torch.set_rng_state(state)
    context = dict(latent_dim=encoder.output_size)
    return model, dict(pretraining_components=head,
                       loss_context=context)


def stochastic_temporal_plan(trainer):
    """Build the stochastic temporal training stages.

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
    from itertools import chain

    from rulforge.components.representation_learning.fine_tuning import ScheduledReadout
    from rulforge.components.generic.training.standard import Standard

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
        policy = ScheduledReadout(model.encoder, model.reg_head, config)
        readout = optimization(config, weight_decay=config["weight_decay"], scheduler="plateau")
        encoder = optimization(config, lr="encoder_lr", weight_decay=config["weight_decay"])
        primary, scheduler = readout.configure(model.reg_head.parameters())
        secondary, _ = encoder.configure(model.encoder.parameters())
        optimizers = OptimizerSequence(primary, secondary)
        policy.optimizers = optimizers.optimizers
        strategy = Standard(lambda _: optimizers, lambda _: scheduler, clip=config["max_grad_norm"])
        yield Stage("probabilistic_readout", model, supervised, config["epochs"], regression,
                    strategy, lambda candidate: list(candidate.parameters()), validate_readout,
                    config["early_stopping"], schedule_before_stop=True, start_epoch=policy.start_epoch)

    return (before,), downstream()


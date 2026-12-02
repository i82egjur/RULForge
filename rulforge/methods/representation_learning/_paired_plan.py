import torch
from functools import partial
from torch.nn import functional as F
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.core.training.stage import Stage
from rulforge.components.generic.training.standard import optimization
from rulforge.methods.direct_regression.supervised import paired_regression_stage


def pair_distance(model, batch, trainer):
    """Compute pair distance.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    batch : tuple
        Paired CNN pretraining batch containing endpoints and the pair target.
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    """
    a, b, distance, _ = batch
    embeddings = model(torch.cat((a, b)))
    return trainer.pretraining_loss(F.pairwise_distance(*embeddings.chunk(2), eps=1e-8),
                                    distance.reshape(-1))

def reconstruct_pair(model, batch, trainer):
    """Reconstruct pair.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    batch : tuple
        Paired CNN pretraining batch containing endpoints and the pair target.
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    """
    a, b, _, domain = batch
    output, target, latent = model(torch.cat((a, b)), return_context=True)
    loss = trainer.pretraining_loss(output, target)
    tradeoff = trainer.hyperparameters["domain_tradeoff"]
    if tradeoff > 0:
        logits = model.domain_disc(latent[:a.size(0)])
        loss = add_weighted_terms(loss, (tradeoff, trainer.auxiliary_losses["domain"](logits, domain)))
    return loss

def transfer_encoder(regression, representation):
    """Copy pretrained encoder weights into the regression model.

    Parameters
    ----------
    regression : torch.nn.Module
        Regression model receiving pretrained parameters.
    representation : torch.nn.Module
        Pretraining model that owns the transferable encoder.
    """
    if regression.encoder is not representation.encoder:
        regression.encoder.load_state_dict(representation.encoder.state_dict())

def paired_cnn_plan(trainer, representation_loss, transfer=None, name="representation"):

    """Build the paired cnn training stages.

    Parameters
    ----------
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    representation_loss : callable
        Objective for the preparation stage of the paired CNN.
    transfer : callable or None
        Optional hook for transferring weights to the downstream model. Default
        is ``None``.
    name : str
        Registered component name. Default is ``'representation'``.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    config, data = trainer.hyperparameters, trainer.loaders
    pairs, supervised = data.train
    model, representation = trainer.model, trainer.pretraining_components
    before = Stage(name, representation, pairs, config["pretrain_epochs"],
                   partial(representation_loss, trainer=trainer),
                   optimization(config, lr="pretrain_lr", weight_decay=config["pretrain_weight_decay"],
                                clip=config["max_grad_norm"]), trainer.pretraining_parameter_selection)

    def downstream():
        if transfer:
            transfer(model, representation)
        yield paired_regression_stage(
            trainer, supervised, data.validation,
            optimization(config, weight_decay=config["weight_decay"], scheduler="plateau", skip_singletons=True))

    return (before,), downstream()


paired_reconstruction_plan = partial(paired_cnn_plan, representation_loss=reconstruct_pair,
                                     transfer=transfer_encoder, name="reconstruction")
pair_distance_plan = partial(paired_cnn_plan, representation_loss=pair_distance, name="pair_distance")

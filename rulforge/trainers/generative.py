"""Energy-model pretraining and transfer to a supervised predictor."""
from functools import partial

import torch
from torch.nn import functional as F

from rulforge.losses.structured import add_weighted_terms
from .base import Stage
from .strategies.optimization import optimization
from .supervised import paired_regression_stage


def energy_loss(model, batch, trainer):
    """Compute energy loss.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    batch : tuple
        Paired CNN pretraining batch containing endpoints and the pair target.
    trainer : rulforge.trainers.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.
    """
    a, b, _, _ = batch
    visible = model.prepare_visible(torch.cat((a, b)))
    with torch.no_grad():
        hidden = model.hidden_sample(visible)
        reconstruction = model.visible_sample(hidden, torch.randn_like(visible))
        negative_hidden = model.hidden_sample(reconstruction)
    return trainer.pretraining_loss(model.phase_statistics(visible, hidden),
                                    model.phase_statistics(reconstruction, negative_hidden))


def copy_rbm_filters(regression, rbm):
    """Transfer the filters learned by the RBM to the CNN encoder.

    Parameters
    ----------
    regression : torch.nn.Module
        Regression model receiving pretrained parameters.
    rbm : torch.nn.Module
        Trained convolutional RBM supplying filters.
    """
    with torch.no_grad():
        regression.encoder.layers[0].weight.copy_(rbm.interaction.weight)
        regression.encoder.layers[1].bias.copy_(rbm.hidden_bias.reshape(-1))


def pair_distance(model, batch, trainer):
    """Compute pair distance.

    Parameters
    ----------
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    batch : tuple
        Paired CNN pretraining batch containing endpoints and the pair target.
    trainer : rulforge.trainers.BaseTrainer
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
    trainer : rulforge.trainers.BaseTrainer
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
    regression.encoder.load_state_dict(representation.encoder.state_dict())


def paired_cnn_plan(trainer, representation_loss, transfer=None, name="representation"):

    """Build the paired cnn training stages.

    Parameters
    ----------
    trainer : rulforge.trainers.BaseTrainer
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

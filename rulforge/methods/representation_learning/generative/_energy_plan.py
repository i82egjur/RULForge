"""Energy-model pretraining and transfer to a supervised predictor."""

import torch


def rbm_transfer_parameters(regression, rbm):
    backbone = getattr(regression.encoder, "backbone", regression.encoder)
    layers = getattr(backbone, "layers", ())
    weight = getattr(layers[0], "weight", None) if len(layers) else None
    bias = getattr(layers[1], "bias", None) if len(layers) > 1 else None
    if (weight is None or weight.shape != rbm.interaction.weight.shape
            or bias is None or bias.shape != rbm.hidden_bias.reshape(-1).shape):
        raise ValueError("RBM filter transfer requires {}'s first two layers to expose weight {} "
                         "and bias {}".format(type(backbone).__name__, tuple(rbm.interaction.weight.shape),
                                            tuple(rbm.hidden_bias.reshape(-1).shape)))
    return weight, bias

def energy_loss(model, batch, trainer):
    """Compute energy loss.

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
    weight, bias = rbm_transfer_parameters(regression, rbm)
    with torch.no_grad():
        weight.copy_(rbm.interaction.weight)
        bias.copy_(rbm.hidden_bias.reshape(-1))


def contrastive_divergence_plan(trainer):
    """Pretrain RBM filters with one contrastive divergence update per batch."""
    from rulforge.methods.representation_learning._paired_plan import paired_cnn_plan

    return paired_cnn_plan(
        trainer, representation_loss=energy_loss, transfer=copy_rbm_filters,
        name="contrastive_divergence",
    )

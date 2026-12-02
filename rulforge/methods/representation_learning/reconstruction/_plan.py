"""Execute the window reconstruction recipe."""

from functools import partial

from rulforge.core.training.stage import Stage
from rulforge.core.training.validation import batch_mean
from rulforge.methods.direct_regression.supervised import gaussian_objective, point_objective, regression_stage
from rulforge.methods.direct_regression.validation import point_validation_score
from rulforge.components.generic.training.standard import optimization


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
    from rulforge.components.generic.encoded_regressor import EncodedRegressor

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
    data = trainer.loaders
    validate_loss = trainer.validation_loss
    regression = point_objective
    if config["training"]["objective"] == "gaussian":
        regression = gaussian_objective
        validate = batch_mean(data.validation, partial(regression, loss=validate_loss),
                              trainer.device, weighted=True)
    else:
        validate = partial(point_validation_score, loader=data.validation,
                           scale=1. if data.scale is None else data.scale,
                           device=trainer.device, criterion=validate_loss)
    start_epoch = (lambda _: trainer.encoder.eval()) if config["training"]["fine_tuning"] == "frozen" else None
    fit = regression_stage(trainer, partial(regression, loss=trainer.regression_loss), validate,
                           start_epoch=start_epoch)
    return (prepare,), (fit,)

"""Shared encoder and readout for paired RUL and RUL differences.

Notes
-----
**siamese**

The siamese preset uses the relational training plan. Shared encoder and
readout, trained with point RUL and an endpoint-pair difference objective.
Start with ordered floating sensor windows (windows, time, channels), grouped
by trajectory. Window pairs retain the trajectory identity and
temporal or label gaps used by the objective. Optimize the sum of absolute
errors at both endpoints and a weighted signed-difference error for each
within-unit pair.

The default components are model=siamese, encoder=pooled_conv,
regressor=siamese_mlp. The configured loss slots are supervised=siamese_mae,
validation=siamese_mae. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.method_catalog`.
"""

from rulforge.core.inference.batches import collect_predictions
from rulforge.methods._prediction import point_result
from rulforge.methods._fitting import _FittableModel


from rulforge.components.representation_learning.metric_learning.siamese_network import SiameseNetwork
from .._relational_plan import siamese_plan


class Siamese(_FittableModel):
    """Convolutional RUL regression with a paired target-gap objective.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    lambda_pen : float or None
        Weight on the Siamese comparison penalty.
    max_grad_norm : float or None
        Maximum gradient norm used for gradient clipping.
    embed_dim : int or None
        Dimension of the embedding used for Siamese comparison.
    hidden_dim : int or None
        Hidden width of the default network.
    kernel_size : int or None
        Temporal convolution kernel width in samples.
    dropout : float or None
        Dropout probability in the default network.
    scheduler_factor : float or None
        Multiplicative reduction applied to the learning rate on a
        validation plateau.
    scheduler_patience : int or None
        Number of epochs of stalled validation progress before reducing the
        learning rate.
    scheduler_min_lr : float or None
        Lower bound on the scheduled learning rate.
    epochs : int or None
        Maximum number of supervised training epochs.
    batch_size : int or None
        Maximum number of observations in a training mini-batch.
    learning_rate : float or None
        Learning rate for the primary training stage.
    lr : float or None, optional
        Historical spelling of learning_rate for existing callers.
    seed : int
        Random seed for initialization and fitting.
    device : str or torch.device or None
        PyTorch device used for training and prediction. None uses the
        library's device selection.
    window_size : int or None
        Number of time steps in each window created from raw trajectories.
    feature_extractor : FeatureExtractor or None
        Sensor feature transformation applied to each window before learned
        encoding.
    encoder : str or torch.nn.Module
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module
        Built-in selection or initialized prediction head that consumes the
        method's representation.
    """

    _stages = staticmethod(siamese_plan)

    _preset = "siamese"

    @staticmethod
    def _forecast(model, loader, scale, device):
        def batch(candidate, x, y):
            if isinstance(x, (tuple, list)):
                x, y = x[0], y[0]
            latent = candidate.embed(x)
            return y, (latent.reshape(x.size(0), -1),), (candidate.predict_y(latent).reshape(-1),)

        return collect_predictions(model, loader, scale, device, batch, point_result)

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, lambda_pen=None, max_grad_norm=None,
                 embed_dim=None, hidden_dim=None, kernel_size=None, dropout=None, scheduler_factor=None,
                 scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None,
                 seed=0, device=None, window_size=None, feature_extractor=None, encoder="original",
                 projector="original", regressor="original"):
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                lambda_pen=lambda_pen,
                max_grad_norm=max_grad_norm,
                architecture=dict(
                    embed_dim=embed_dim,
                    hidden_dim=hidden_dim,
                    kernel_size=kernel_size,
                    dropout=dropout,
                ),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )

    _network = SiameseNetwork

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        (sample, _), _ = next(iter(data.train))
        model = SiameseNetwork(in_channels=sample.size(-1),
            feature_extractor=feature_extractor,
            selections=config["architectures"],
            **config["architecture"])
        return model, {}


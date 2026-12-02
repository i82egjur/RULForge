"""Sequential Gaussian latent states for semi-supervised RUL prediction.

Notes
-----
**sam_svae**

The sam_svae preset uses the reconstruction training plan. Separate supervised
and unsupervised paths with sequential Gaussian latent state and predictive
Gaussian output. Exact protocol attribution is unresolved. Start with ordered
floating sensor windows (windows, time, channels), grouped by trajectory. The
loader supplies ordered sequences and the scored output corresponds to the last
step. Use a negative ELBO with Gaussian observation likelihood and sequential
posterior-to-prior KL for the supervised and optional unlabelled branches.

The default components are model=sequential_vae, encoder=sam_bigru,
regressor=gaussian_mlp, decoder=gaussian_mlp, label_encoder=sam_bigru,
prior=gaussian_latent_mlp, posterior=gaussian_latent_mlp. The configured loss
slots are supervised=sequential_elbo, auxiliary=sequential_elbo,
validation=rmse. Prediction returns Gaussian mean and positive standard
deviation vectors (observations,) in dataset RUL units. The named preset and
dataset determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.method_catalog`.

Base preset options

* ``lambda_u`` (float, default 1.0)
  Weight of the optional unlabelled sequential objective.
"""

import numpy as np

from rulforge.methods._fitting import _FittableModel
from rulforge.components.representation_learning.generative.sequential.sequence_network import _SAMSVAE
from .._sequential_plan import sequential_forecast, sequential_plan


class SAMSVAE(_FittableModel):
    """Sequential variational model with Gaussian RUL and unlabelled reconstruction.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    weight_decay : float or None
        Optimizer weight decay coefficient.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    lambda_u : float or None
        Weight on auxiliary unlabelled reconstruction.
    max_grad_norm : float or None
        Maximum gradient norm used for gradient clipping.
    hidden_dim : int or None
        Hidden width of the default network.
    latent_dim : int or None
        Dimension of the learned latent representation.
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
    decoder : str or torch.nn.Module
        Built-in selection or initialized decoder satisfying the method's
        reconstruction or generation contract.
    """

    _stages = staticmethod(sequential_plan)
    _forecast = staticmethod(sequential_forecast)
    _sequence_targets = True

    def _prediction_data(self, trainer, runs, targets):
        steps = np.arange(runs[0].shape[1] - 1, -1, -1, dtype=np.float32)
        runs = [run[-1:] for run in runs]
        targets = [target[-1:] if target.ndim == 2 else target[-1:] + steps[None, :]
                   for target in targets]
        return super()._prediction_data(trainer, runs, targets)

    _preset = "sam_svae"

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, lambda_u=None,
                 max_grad_norm=None, hidden_dim=None, latent_dim=None,
                 scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None,
                 batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None,
                 encoder="original", projector="original", regressor="original", decoder="original"):
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                lambda_u=lambda_u,
                max_grad_norm=max_grad_norm,
                architecture=dict(hidden_dim=hidden_dim, latent_dim=latent_dim),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )
        if decoder is None:
            self._components["decoder"] = None

    _network = _SAMSVAE

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        sample = next(iter(data.train[0]))[0]
        selections = config["architectures"]
        if selections.get("decoder") is None and data.train[1] is not None and config["lambda_u"] != 0:
            raise ValueError("SAMSVAE requires a Gaussian sensor decoder for the unlabelled ELBO")
        model = _SAMSVAE(input_dim=sample.shape[-1],
            feature_extractor=feature_extractor,
            selections=selections,
            **config["architecture"])
        return model, {}

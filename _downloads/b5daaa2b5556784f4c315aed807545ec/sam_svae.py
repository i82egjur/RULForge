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
    """Sequential variational model with Gaussian RUL and unlabelled reconstruction."""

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

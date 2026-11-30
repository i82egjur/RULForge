"""Flipout LSTM layers and Bayesian Gaussian RUL regression.

Notes
-----
**bayesian_lstm**

The bayesian_lstm preset uses the supervised training plan. Flipout recurrent
weights and a conditional Gaussian head implement the epistemic and aleatoric
mechanism. Current evaluation uses predictive Gaussian mixtures and the
benchmark schedule. Start with ordered floating sensor windows (windows, time,
channels), grouped by trajectory. Fit the recurrent encoder and dense Flipout
head with Gaussian negative log likelihood plus weighted parameter KL. At
inference, each posterior weight draw supplies its own conditional Gaussian.

The default components are model=bayesian_rul, encoder=bayesian_lstm,
regressor=bayesian_mlp. The configured loss slots are
supervised=bayesian_gaussian, validation=rmse. Prediction returns equally
weighted Gaussian location and standard deviation arrays (components,
observations) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.model_catalog`.

References
----------
A probabilistic Bayesian recurrent neural network for remaining useful life
prognostics considering epistemic and aleatory uncertainties (2021).
https://doi.org/10.1002/stc.2811

"""

from ..._fitting import _FittableModel


from rulforge.models.bayesian.flipout_lstm.bayesian_network import BayesianRUL


class BayesianLSTM(_FittableModel):
    """Flipout LSTM with a Gaussian predictive mixture."""

    _preset = "bayesian_lstm"

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, max_grad_norm=None,
                 kl_weight=None, validation_draws=None, hidden_dim=None, dense_size1=None,
                 dense_size2=None, min_std=None, prior_std=None, initial_rho=None,
                 exponential_smoothing=None, smoothing_span=None, draws=None, scheduler_factor=None,
                 scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, lr=None,
                 seed=0, device=None, window_size=None, feature_extractor=None, encoder=None,
                 projector="original", regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                max_grad_norm=max_grad_norm,
                kl_weight=kl_weight,
                validation_draws=validation_draws,
                architecture=dict(
                    hidden_dim=hidden_dim,
                    dense_size1=dense_size1,
                    dense_size2=dense_size2,
                    min_std=min_std,
                    flipout=dict(prior_std=prior_std, initial_rho=initial_rho),
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
                inference=dict(draws=draws),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )

    _network = BayesianRUL

    def _initialize_network(self, config, loaders, device, extractor):
        sample, _ = next(iter(loaders.train))
        length, channels = sample.shape[1:]
        return type(self)._network(seq_len=length, input_dim=channels,
                                   selections=config["architectures"], feature_extractor=extractor,
                                   **config["architecture"]), {}

from .bayesian_network import BayesianRUL

"""SRGAN(-S) regression with optional handcrafted input features.

Notes
-----
**gan**

The gan preset uses the adversarial training plan. Uses the repository SRGAN-S
discriminator and generator with optional evidential, generated and neighbor
objectives. The generated contribution and evidential mode are disabled by
default. Start with ordered floating sensor windows (windows, time, channels),
grouped by trajectory. The suspension batch describes one censored trajectory
with observation times and reference neighbors. Fit labelled point MSE and the
configured suspension-history terms. The optional generator and evidential head
add separate objectives when enabled in compatible configurations.

The default components are model=gan, discriminator=discriminator,
decoder=conditional_generator, encoder=stacked_lstm, regressor=sigmoid_linear,
evidential_regressor=evidential. The configured loss slots are supervised=mse,
validation=rmse, evidential=evidential_nll, censored=gan_censored,
generator=mse. Prediction returns a deterministic point vector (observations,)
in dataset RUL units. The named preset and dataset determine architecture
geometry, training options and which component substitutions are accepted.
Inspect the resolved settings with :func:`rulforge.method_catalog`.

References
----------
A semi-supervised GAN method for RUL prediction using failure and suspension
histories. https://doi.org/10.1016/j.ymssp.2021.108657

"""

from rulforge.core.inference.batches import collect_predictions
from rulforge.methods._prediction import point_batch, point_result
from rulforge.methods._fitting import _FittableModel


from rulforge.components.representation_learning.generative.adversarial.gan_network import SRGANRUL

from functools import partial
from ._trainer import AdversarialTrainer


class SRGAN(_FittableModel):
    """Adversarial RUL regression with censor-aware training."""

    _trainer_class = AdversarialTrainer
    _stages = None
    _validation_loader_index = 0
    _preset = "gan"

    @staticmethod
    def _forecast(model, loader, scale, device):
        def batch(candidate, x, y):
            return point_batch(candidate, candidate.discriminator.input_layout(x), y)

        return collect_predictions(model, loader, scale, device, batch, point_result)

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, use_generator=None,
                 evidential=None, dropout=None, channels_first=None, hidden_sizes=None,
                 generator_hidden_sizes=None, noise_dim=None, k_neighbors=None, lambda_ft=None,
                 lambda_st=None, lambda_matching=None, lambda_generated=None,
                 evidential_regularization=None, lambda_neighbor=None, grad_clip=None,
                 scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None,
                 batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None,
                 encoder="original", projector="original", regressor="original", decoder="original"):
        if decoder is None and use_generator is True:
            raise ValueError("SRGAN use_generator=True requires a decoder")
        if decoder not in (None, "original") and use_generator is False:
            raise ValueError("SRGAN use_generator=False cannot use a custom decoder")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                architecture=dict(
                    use_generator=False if decoder is None else use_generator,
                    evidential=evidential,
                    dropout=dropout,
                    channels_first=channels_first,
                    hidden_sizes=hidden_sizes,
                    generator_hidden_sizes=generator_hidden_sizes,
                    noise_dim=noise_dim,
                ),
                preprocessing=dict(k_neighbors=k_neighbors),
                objective=dict(
                    lambda_ft=lambda_ft,
                    lambda_st=lambda_st,
                    lambda_matching=lambda_matching,
                    lambda_generated=lambda_generated,
                    evidential_regularization=evidential_regularization,
                    lambda_neighbor=lambda_neighbor,
                    grad_clip=grad_clip,
                ),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )
        if regressor not in (None, "original"):
            key = "evidential_regressor" if self._config["architecture"]["evidential"] else "regressor"
            self._components[key] = regressor
        if not self._config["architecture"]["use_generator"] and self._config["objective"]["lambda_generated"]:
            raise ValueError("SRGAN generated-feature training requires a conditional decoder")

    _network = SRGANRUL

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        from rulforge.components._loss_registry import stage_options
        from rulforge.components.representation_learning.generative.adversarial.alternating import Alternating
        from rulforge.components.generic.training.standard import OPTIMIZERS, SCHEDULERS

        sample = next(iter(data.train[0]))[0]
        length, channels = sample.shape[1:]
        selections = config["architectures"]
        model = SRGANRUL(input_dim=channels,
            seq_len=length,
            feature_extractor=feature_extractor,
            selections=selections,
            **config["architecture"])
        strategy = Alternating(
            partial(OPTIMIZERS["adam"], lr=config["lr"], weight_decay=config["weight_decay"]),
            model.discriminator, model.generator, partial(SCHEDULERS["plateau"], **config["scheduler"]),
            config["objective"]["grad_clip"])
        return model, dict(optimization_strategy=strategy,
                           generated_weight=stage_options(config, "censored")[1]["generated_weight"])

from rulforge.components.representation_learning.generative.adversarial.gan_network import SRGANRUL

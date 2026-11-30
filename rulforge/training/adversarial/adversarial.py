"""Censored GAN training with ordered discriminator and generator updates."""

import torch
from ..validation import point_validation_score
from rulforge.losses.pretraining.composite import add_weighted_terms
from ..base import BaseTrainer
from ..stage import Stage
from ..strategies.optimization.alternating import Alternating
from .epoch_batches import EpochBatches


class AdversarialTrainer(BaseTrainer):
    """Update the discriminator and optional generator on their respective
    objectives.

    Parameters
    ----------
    *args : tuple
        Positional arguments accepted by BaseTrainer.
    generated_weight : float
        Weight on the generated contribution. Zero disables its contribution.
    **kwargs : dict
        Keyword options passed through to the component or operation.
    """
    def __init__(self, *args, generated_weight, **kwargs):
        """See the class documentation for initialization parameters."""
        super().__init__(*args, **kwargs)
        if not isinstance(self.optimization_strategy, Alternating):
            raise TypeError("GAN fitting requires alternating optimization")
        self.discriminator = self.optimization_strategy.discriminator
        self.generator = self.optimization_strategy.generator
        self._trainable = {module: tuple(parameter for parameter in module.parameters() if parameter.requires_grad)
                           for module in (self.discriminator, self.generator) if module is not None}
        self.generated_weight = generated_weight
        if self.generator is None and generated_weight:
            raise ValueError("A generated-feature objective requires a generator")
        if not callable(self.pretraining_loss):
            raise TypeError("GAN fitting requires a censoring objective")
        if generated_weight > 0 and not callable(self.auxiliary_losses.get("generator")):
            raise TypeError("Generator fitting requires a generator objective")

    def _stages(self):
        config, data = self.hyperparameters, self.loaders
        labelled, censored = data.train
        validation, _ = data.validation
        if not len(labelled):
            raise ValueError("The supervised discriminator loader is empty")
        return (), (Stage("adversarial", self.model, EpochBatches(labelled, censored), config["epochs"],
                          self._supervised, self.optimization_strategy, self.fine_tuning_strategy,
                          lambda model: point_validation_score(
                              model, validation, data.scale, self.device,
                              lambda x: self._point(model(self.discriminator.input_layout(x))), self.validation_loss),
                          config["early_stopping"], schedule_before_stop=True),)

    @staticmethod
    def _point(output):
        return (output[0] if isinstance(output, tuple) else output).reshape(-1)

    def _supervised(self, output, target):
        if isinstance(output, (tuple, list)):
            return self.auxiliary_losses["evidential"](output, target)
        return self.regression_loss(self._point(output), target)

    def _fake(self, target):
        noise = torch.randn(len(target), self.generator.noise_dim, device=self.device, dtype=target.dtype)
        result = self.generator(noise, target.reshape(-1, 1))
        expected = (len(target), *self.model.generated_shape)
        if getattr(result, "shape", None) != expected:
            raise ValueError("SRGAN decoder {} must generate conditioned windows of shape {}".format(
                type(self.generator).__name__, expected))
        return result

    def _set_trainable(self, module, enabled):
        for parameter in self._trainable[module]:
            parameter.requires_grad_(enabled)

    def _training_step(self, stage, batch, optimizers):
        discriminator, generator = self.discriminator, self.generator
        disc_optimizer, gen_optimizer = optimizers
        optimize = self.optimization_strategy.update_component
        batch = self._to_device(batch)
        if not isinstance(batch, dict):
            x, y = batch
            return optimize(disc_optimizer, lambda: self._supervised(
                discriminator(discriminator.input_layout(x)), y.reshape(-1)), discriminator)

        settings = self.hyperparameters["objective"]
        inputs = discriminator.input_layout(batch["x_c"])
        neighbors = discriminator.input_layout(batch["x_neighbor"])
        target = batch["y_neighbor"].reshape(-1)
        if generator is not None:
            self._set_trainable(generator, False)
        self._set_trainable(discriminator, True)
        prepared = None

        def disc_loss():
            nonlocal prepared
            output, features, prepared = discriminator(inputs, return_input=True)
            _, neighbor_features, prepared_neighbor = discriminator(neighbors, return_input=True)
            fake_features = (discriminator.features(self._fake(target), extracted=True)
                             if generator is not None else features.detach())
            loss = self.pretraining_loss(self._point(output), batch["t"], batch["t_c"],
                                         self.loaders.scale, features, neighbor_features, fake_features)
            if settings["lambda_neighbor"]:
                neighbor = self._supervised(discriminator(prepared_neighbor, extracted=True), target)
                loss = add_weighted_terms(loss, (settings["lambda_neighbor"], neighbor))
            return loss

        value = optimize(disc_optimizer, disc_loss, discriminator)
        if self.generated_weight > 0:
            self._set_trainable(discriminator, False)
            self._set_trainable(generator, True)

            def gen_loss():
                with torch.no_grad():
                    wanted = discriminator.features(prepared, extracted=True).mean(0)
                generated = discriminator.features(self._fake(target), extracted=True)
                return self.auxiliary_losses["generator"](generated.mean(0), wanted)

            try:
                value += optimize(gen_optimizer, gen_loss, generator)
            finally:
                self._set_trainable(discriminator, True)
        return value

    @staticmethod
    def set_grad(module, enabled):
        """Set the gradient flag on all parameters of the given module.

        Parameters
        ----------
        module : torch.nn.Module
            Module whose parameters participate in the operation.
        enabled : bool
            Value assigned to the requires_grad flags.
        """
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)


set_grad = AdversarialTrainer.set_grad

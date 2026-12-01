"""Optimization and fitted state for the survival predictor family."""
import numpy as np
import torch

from rulforge.data.sampling.loader_partitions import LoaderPartitions
from rulforge.data.survival import fixed_landmark
from rulforge.core.inference.batches import prediction_batches
from rulforge.core.inference.modes import evaluation_mode
from rulforge.core.training.epochs import training_epochs
from rulforge.core.training.update import gradient_update
from rulforge.components.survival.distributions.fitting import breslow_baseline, reverse_kaplan_meier, time_geometry
from rulforge.components.survival.losses.weibull import COX
from rulforge.methods._experiment import BaseTrainer


class SurvivalTrainer(BaseTrainer):
    """Fit censored marginal or common-landmark joint objectives."""

    def __init__(self, model, kind, objective, options, device, train=None, validation=None):
        super().__init__(
            regression_loss=objective,
            fine_tuning_strategy=lambda net: net.parameters(), hyperparameters=options,
            data=LoaderPartitions(train, validation, None), model=model, device=device,
            random_seed=options["seed"], model_name=kind,
        )
        self.kind = kind
        self.options = options

    @property
    def fitted(self):
        """Checkpointed geometry, support and training censoring fit."""
        return self._stage_state["survival"]

    def output(self, x):
        """Predict raw head outputs in bounded batches."""
        with evaluation_mode(self.model):
            batches = self._batches(torch.from_numpy(x))
            outputs = prediction_batches(batches, lambda batch: self.model(batch.to(self.device)).double().cpu())
            return torch.cat(tuple(outputs))

    def _batches(self, values):
        batch = self.options["batch_size"]
        return (values[start:start + batch] for start in range(0, len(values), batch))

    def _score(self, output, data):
        return self.regression_loss(output.double(), data, self.fitted, self.options)

    def _validate_observations(self, split):
        if (self.kind == "weibull_discrete" and not np.equal(
                np.round(split["duration"]), split["duration"]).all()):
            raise ValueError("Discrete Weibull requires integer durations")
        if self.kind in COX + ("weibull", "weibull_ph"):
            if ((split["duration"] == 0) & (split["event"] != 0)).any():
                raise ValueError("This continuous formulation requires positive failure durations")

    def _validation_loss(self, validation):
        if validation is None:
            return float("nan")
        if self.kind in COX and not validation["event"].any():
            return float("nan")
        if self.fitted["edges"] is not None and (validation["duration"] > self.fitted["horizon"]).any():
            return float("nan")
        with torch.no_grad():
            return self._score(self.output(validation["x"]), validation).item()

    def fit(self):
        """Train for the specified epoch budget and estimate training-only state."""
        train, validation = self.data.train, self.data.validation
        for split in (train, validation):
            if split is not None:
                self._validate_observations(split)
        landmark = fixed_landmark(train)
        joint = self.kind in COX or self.kind == "deephit"
        if joint and (landmark is None or (validation is not None and fixed_landmark(validation) != landmark)):
            raise ValueError("Cox and DeepHit require one window per asset at the same common landmark")
        scale, horizon, edges = time_geometry(train, self.kind, self.options["bins"])
        censoring = (None if landmark is None else reverse_kaplan_meier(train["duration"], train["event"]))
        self._stage_state["survival"] = dict(
            kind=self.kind, scale=scale, horizon=horizon, edges=edges,
            baseline=None, censoring=censoring, landmark=landmark, shape=tuple(train["x"].shape[1:]),
            train_count=len(train["x"]), train_events=int(train["event"].sum()),
            train_assets=tuple(dict.fromkeys(train["asset_id"])),
        )
        rng = np.random.RandomState(self.random_seed)
        optimizer_type = torch.optim.SGD if self.options["optimizer"] == "sgd" else torch.optim.Adam
        optimizer = optimizer_type(self.model.parameters(), lr=self.options["lr"])
        inputs = torch.from_numpy(train["x"])
        def batches():
            return [np.arange(len(inputs))] if joint else self._batches(rng.permutation(len(inputs)))

        def step(indices):
            data = {key: train[key][indices] for key in ("duration", "event", "weight")}

            def objective():
                pieces = [self.model(batch.to(self.device))
                          for batch in self._batches(inputs[indices.tolist()])]
                return self._score(torch.cat(pieces), data)

            def gradient_maximum():
                nonlocal maximum
                gradients = [p.grad.detach().abs().max()
                             for p in self.model.parameters() if p.grad is not None]
                maximum = torch.stack(gradients).max().item()
                if not np.isfinite(maximum):
                    raise FloatingPointError("A survival gradient became nonfinite")

            maximum = 0.
            value = gradient_update(optimizer, objective, gradient_maximum)
            return len(indices) * value, maximum

        self.history = []
        for _, updates in training_epochs(self.model, self.options["epochs"], batches, step):
            loss_sum, max_gradient = 0., 0.
            for loss, gradient in updates:
                loss_sum += loss
                max_gradient = max(max_gradient, gradient)
            self.history.append(dict(train_loss=loss_sum / len(inputs),
                                     validation_loss=self._validation_loss(validation),
                                     max_abs_gradient=max_gradient))
        if self.kind in COX:
            self.fitted["baseline"] = breslow_baseline(
                self.output(train["x"]).numpy(), train["duration"], train["event"], self.kind, scale)
        self.model.eval()
        return self.model

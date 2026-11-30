"""Optimization and fitted state for the survival predictor family."""
import numpy as np
import torch

from rulforge.data.sampling.loader_partitions import LoaderPartitions
from rulforge.data.survival import fixed_landmark
from rulforge.inference.modes import inference_mode
from rulforge.losses.survival.weibull import (
    COX,
    DISCRETE_GRID,
    WEIBULL,
    time_density_nll,
    weibull_nll,
    weibull_parameters,
)
from rulforge.losses.survival.discrete import (
    binary_survival_nll,
    deephit_ranking,
    discrete_indices,
    discrete_log_mass,
    discrete_nll,
    log_cumulative_sum,
    piecewise_nll,
)
from rulforge.losses.pretraining.composite import add_weighted_terms
from rulforge.losses.survival.cox import cox_cc_nll, cox_ph_nll, cox_risk_sets, cox_time_nll, cox_time_score
from .base import BaseTrainer


class SurvivalTrainer(BaseTrainer):
    """Fit censored marginal or common-landmark joint objectives."""

    def __init__(self, model, kind, options, device, train=None, validation=None):
        super().__init__(
            encoder=None, regressor=None, regression_loss=self.objective,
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
        with torch.no_grad(), inference_mode(self.model):
            return torch.cat([self.model(batch.to(self.device)).double().cpu()
                              for batch in self._batches(torch.from_numpy(x))])

    def _batches(self, values):
        batch = self.options["batch_size"]
        return (values[start:start + batch] for start in range(0, len(values), batch))

    def objective(self, output, data, rng=None):
        """Calculate the full appropriate loss on the supplied cohort or batch."""
        kind = self.kind
        duration, event = data["duration"], data["event"]
        scale, edges = self.fitted["scale"], self.fitted["edges"]
        output = output.double()
        if kind in COX:
            if kind == "cox_cc" and rng is not None:
                return cox_cc_nll(output, duration, event, rng, self.options["controls"])
            if kind == "cox_time":
                return cox_time_nll(output, duration, event, scale)
            return cox_ph_nll(output, duration, event)

        observed = output.new_tensor(duration / scale)
        indicator = torch.as_tensor(event, dtype=torch.long, device=output.device)
        weight = output.new_tensor(data["weight"])
        if kind in WEIBULL:
            alpha, beta = weibull_parameters(output, kind)
            step = 1 / scale if kind == "weibull_discrete" else None
            loss = weibull_nll(alpha, beta, observed, indicator, step)
            if step is None:
                loss = time_density_nll(loss, indicator, scale)
        elif kind == "piecewise_hazard":
            loss = piecewise_nll(output, output.new_tensor(edges / scale), observed, indicator)
            loss = time_density_nll(loss, indicator, scale)
        else:
            event_bin, survived = discrete_indices(edges, duration)
            observed_bin = torch.as_tensor(event_bin, dtype=torch.long, device=output.device)
            completed = torch.as_tensor(survived, dtype=torch.long, device=output.device)
            if kind == "bce_survival":
                loss = binary_survival_nll(output, observed_bin, completed, indicator)
            else:
                log_mass = discrete_log_mass(output, kind)
                loss = discrete_nll(log_mass, observed_bin, completed, indicator)
                if kind == "deephit":
                    rank = deephit_ranking(log_mass, event_bin, survived, duration, event, self.options["sigma"])
                    alpha = self.options["likelihood_weight"]
                    return add_weighted_terms(alpha * loss.mean(), (1 - alpha, rank))
        return (loss * weight).mean()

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
            return self.objective(self.output(validation["x"]), validation).item()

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
        scale, horizon, edges = SurvivalTrainer._time_geometry(train, self.kind, self.options["bins"])
        censoring = (None if landmark is None else SurvivalTrainer.reverse_kaplan_meier(train["duration"], train["event"]))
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
        self.history = []
        for _ in range(self.options["epochs"]):
            self.model.train()
            loss_sum = 0.
            max_gradient = 0.
            subsets = ([np.arange(len(inputs))] if joint else self._batches(rng.permutation(len(inputs))))
            for indices in subsets:
                data = {key: train[key][indices] for key in ("duration", "event", "weight")}
                optimizer.zero_grad()
                pieces = [self.model(batch.to(self.device)) for batch in self._batches(inputs[indices.tolist()])]
                loss = self.objective(torch.cat(pieces), data, rng)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("The survival objective became nonfinite")
                loss.backward()
                gradients = [p.grad.detach().abs().max()
                             for p in self.model.parameters() if p.grad is not None]
                maximum = torch.stack(gradients).max().item()
                if not np.isfinite(maximum):
                    raise FloatingPointError("A survival gradient became nonfinite")
                max_gradient = max(max_gradient, maximum)
                optimizer.step()
                loss_sum += len(indices) * loss.item()
            self.history.append(dict(train_loss=loss_sum / len(inputs),
                                     validation_loss=self._validation_loss(validation),
                                     max_abs_gradient=max_gradient))
        if self.kind in COX:
            self.fitted["baseline"] = SurvivalTrainer.breslow_baseline(
                self.output(train["x"]).numpy(), train["duration"], train["event"], self.kind, scale)
        self.model.eval()
        return self.model

    @staticmethod
    def reverse_kaplan_meier(duration, event):
        """Fit censoring survival with observed failures removed before tied censors."""
        times, inverse, counts = np.unique(duration, return_inverse=True, return_counts=True)
        censored = np.bincount(inverse, weights=1 - event, minlength=len(times))
        risk = np.cumsum(counts[::-1])[::-1] - (counts - censored)
        fraction = np.divide(censored, risk, out=np.zeros_like(censored), where=risk > 0)
        return times, np.cumprod(1. - fraction)

    @staticmethod
    def breslow_baseline(output, duration, event, kind, scale):
        """Return event times and log baseline increments using training risk sets."""
        times = np.unique(duration[event != 0])
        if kind != "cox_time":
            order, ends = cox_risk_sets(duration)
            log_risk = log_cumulative_sum(output[order, 0])
            died = np.flatnonzero(event[order])
            matching = np.searchsorted(times, duration[order[died]])
            denominators = np.empty(len(times))
            denominators[matching] = log_risk[ends[died]]
            return times, np.log(np.bincount(matching, minlength=len(times))) - denominators
        increments = []
        for time in times:
            at_risk = output[duration >= time]
            score = cox_time_score(at_risk[:, 0], at_risk[:, 1], time / scale)
            failures = ((duration == time) & (event != 0)).sum()
            increments.append(np.log(failures) - np.logaddexp.reduce(score))
        return times, np.asarray(increments)

    @staticmethod
    def _time_geometry(train, kind, bins):
        duration, event = train["duration"], train["event"]
        maximum = float(duration.max())
        positive = duration[duration > 0]
        if not len(positive):
            raise ValueError("Survival fitting requires some positive observed follow-up")
        if kind in COX and not event.any():
            raise ValueError("Cox training requires observed failures to identify a baseline")
        if kind in COX + ("weibull", "weibull_ph") and ((duration == 0) & (event != 0)).any():
            raise ValueError("This continuous formulation requires positive failure durations")
        edges = None
        if kind in DISCRETE_GRID or kind == "piecewise_hazard":
            edges = np.linspace(0., maximum, num=bins + 1)
            if (np.diff(edges) <= 0).any():
                raise ValueError("The training time range is too small for the requested bins")
        return float(positive.mean()), maximum, edges


reverse_kaplan_meier = SurvivalTrainer.reverse_kaplan_meier
breslow_baseline = SurvivalTrainer.breslow_baseline

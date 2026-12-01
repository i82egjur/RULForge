"""Analytic fixtures for the native survival methods and public contracts."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from rulforge import Evaluator, evaluate_predictions
from rulforge.data import SurvivalTarget
from rulforge.data.survival import survival_split
from rulforge.components.survival.distributions.residual import SurvivalDistribution
from rulforge.components.survival.losses import (
    binary_survival_nll,
    cox_cc_nll,
    cox_ph_nll,
    cox_time_nll,
    deephit_ranking,
    discrete_indices,
    discrete_log_mass,
    discrete_nll,
    piecewise_nll,
    weibull_nll,
)
from rulforge.methods import CoxPH, DeepHit, WeibullRUL
from rulforge.components.survival.distributions.fitting import breslow_baseline, reverse_kaplan_meier


def double(values, gradients=False):
    return torch.tensor(values, dtype=torch.double, requires_grad=gradients)


def fitted(kind, horizon=2., edges=None, baseline=None, censoring=None):
    return dict(kind=kind, horizon=horizon, scale=1., edges=edges, baseline=baseline,
                landmark=10., censoring=censoring)


class SurvivalMathTest(unittest.TestCase):
    def test_continuous_weibull_density_censor_and_origin(self):
        scale = double([2., 2., 2.], True)
        shape = double([1., 1., 1.], True)
        nll = weibull_nll(scale, shape, double([2., 2., 0.]), torch.tensor([1, 0, 0]))
        np.testing.assert_allclose(nll.detach().numpy(), [1. + math.log(2.), 1., 0.])
        nll.sum().backward()
        self.assertTrue(torch.isfinite(scale.grad).all().item())
        self.assertTrue(torch.isfinite(shape.grad).all().item())
        with self.assertRaisesRegex(ValueError, "positive duration"):
            weibull_nll(scale, shape, double([2., 2., 0.]), torch.tensor([1, 0, 1]))

    def test_discrete_weibull_intervals_and_backward(self):
        scale = double([2.] * 5, True)
        shape = double([1.] * 5, True)
        times = double([2., 2., 0., 0., 1.])
        nll = weibull_nll(scale, shape, times, torch.tensor([1, 0, 1, 0, 1]), step=1.)
        first = -math.log(-math.expm1(-0.5))
        np.testing.assert_allclose(nll.detach().numpy(), [0.5 + first, 1., first, 0., first])
        nll.sum().backward()
        self.assertTrue(torch.isfinite(scale.grad).all().item())
        self.assertTrue(torch.isfinite(shape.grad).all().item())

    def test_discrete_normalization_tail_and_boundaries(self):
        edges = np.asarray([0., 1., 2.])
        grid = [0., 0.9, 1., 2.]
        observed, completed = discrete_indices(edges, np.asarray(grid))
        np.testing.assert_array_equal(observed, [0, 0, 0, 1])
        np.testing.assert_array_equal(completed, [0, 0, 1, 2])
        pairs = {
            "pmf": ([0., 0.], [1. / 3.] * 3),
            "mtlr": ([math.log(2.), math.log(3.)], [0.6, 0.3, 0.1]),
            "logistic_hazard": ([0., 0.], [0.5, 0.25, 0.25]),
        }
        for kind, (logits, expected) in pairs.items():
            with self.subTest(kind=kind):
                output = double([logits] * 4, True)
                mass = discrete_log_mass(output, kind)
                np.testing.assert_allclose(mass.exp()[0].detach().numpy(), expected)
                loss = discrete_nll(mass, torch.from_numpy(observed), torch.from_numpy(completed),
                                    torch.tensor([0, 1, 0, 0]))
                np.testing.assert_allclose(loss.detach().numpy(),
                                           -np.log([1., expected[0], sum(expected[1:]), expected[-1]]))
                loss.mean().backward()
                self.assertTrue(torch.isfinite(output.grad).all().item())
                dist = SurvivalDistribution(output, fitted(kind, edges=edges))
                np.testing.assert_allclose(dist.tail_mass, expected[-1])
                np.testing.assert_allclose(dist.survival(grid)[0], [1., 1., sum(expected[1:]), expected[-1]])
                self.assertTrue(np.isnan(dist.quantiles([0.99])).all())
                self.assertTrue(np.isnan(dist.survival([3.])).all())

    def test_monotone_binary_objective(self):
        output = double([[0., 0.]] * 3, True)
        nll = binary_survival_nll(output, torch.tensor([0, 0, 1]), torch.tensor([0, 1, 2]),
                                  torch.tensor([1, 0, 0]))
        np.testing.assert_allclose(nll.detach().numpy(),
                                   [-math.log(.5 * .75) / 2, -math.log(.5) / 2, -math.log(.5 * .25) / 2])
        nll.sum().backward()
        self.assertTrue(torch.isfinite(output.grad).all().item())

    def test_piecewise_exposure_continuous_inversion(self):
        output = double([[0., math.log(math.expm1(2.))]] * 3, True)
        edges = double([0., 1., 2.])
        nll = piecewise_nll(output, edges, double([1., 1.25, 1.5]), torch.tensor([1, 0, 1]))
        rate = math.log(2.) + 1e-8
        next_rate = 2. + 1e-8
        np.testing.assert_allclose(nll.detach().numpy(),
                                   [rate - math.log(rate), rate + .25 * next_rate,
                                    rate + .5 * next_rate - math.log(next_rate)])
        nll.sum().backward()
        self.assertTrue(torch.isfinite(output.grad).all().item())
        dist = SurvivalDistribution(output, fitted("piecewise_hazard", edges=edges.numpy()))
        for probability in (0.1, 0.5, 0.8):
            time = dist.quantiles(probability)[0, 0]
            self.assertAlmostEqual(dist.cdf(time)[0, 0], probability)
        self.assertTrue((np.diff(dist.survival(np.linspace(0, 2, 21))) <= 0).all())

    def test_cox_exact_ties_zero_events_and_time_interaction(self):
        scores = double([0., 1., 2., 3.], True)
        time = np.array([1., 1., 1., 2.])
        event = np.array([1, 0, 1, 0])
        loss = cox_ph_nll(scores, time, event)
        expected = np.logaddexp.reduce([0., 1., 2., 3.]) - 1.
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        np.testing.assert_allclose(scores.grad.numpy(), np.exp(np.arange(4) - expected - 1.) - [.5, 0, .5, 0])
        coefficients = double([[0., 0.], [1., 0.], [2., 0.], [3., 0.]], True)
        time_loss = cox_time_nll(coefficients, time, event, 1.)
        self.assertAlmostEqual(time_loss.item(), expected)
        time_loss.backward()
        np.testing.assert_allclose(coefficients.grad.numpy()[:, 0], scores.grad.numpy())
        np.testing.assert_allclose(coefficients.grad.numpy()[:, 1], scores.grad.numpy())
        zero = double([1., 2.], True)
        no_event = cox_ph_nll(zero, np.array([1., 2.]), np.array([0, 0]))
        no_event.backward()
        np.testing.assert_array_equal(zero.grad.numpy(), [0., 0.])
        baseline = breslow_baseline(scores.detach().numpy()[:, None], time, event, "cox_ph", 1.)
        np.testing.assert_allclose(baseline[0], [1.])
        np.testing.assert_allclose(np.exp(baseline[1]), [2. / np.exp(np.arange(4)).sum()])
        dist = SurvivalDistribution(scores[:, None], fitted("cox_ph", baseline=baseline))
        np.testing.assert_allclose(dist.survival([0.])[:, 0], 1.)
        self.assertTrue(np.isnan(dist.mean()).all())
        self.assertTrue(np.isnan(dist.negative_log_likelihood(time, event)).all())
        self.assertAlmostEqual(cox_cc_nll(scores, time, event, np.random.RandomState(2), 3).item(), expected)

    def test_deephit_uses_only_strict_comparable_pairs_and_exact_gradient(self):
        output = double([[0.1, 0.2], [0.2, 0.1], [-1., 1.], [1., -1.]], True)
        bins = np.array([0, 0, 0, 1])
        event = np.asarray([1, 0, 1, 0])
        time = np.array([1., 1., 1., 2.])
        log_mass = discrete_log_mass(output, "deephit")
        risk = log_mass.exp()[:, 0]
        expected = (((risk[3] - risk[0]) / 0.2).exp() + ((risk[3] - risk[2]) / 0.2).exp()) / 2
        # Censoring through the first event edge gives a valid comparison.
        rank = deephit_ranking(log_mass, bins, [1, 1, 1, 1], time, event, 0.2, block=1)
        # A comparator censored inside the first bin contributes no rank term.
        absent = deephit_ranking(log_mass, bins, [1, 1, 1, 0], time, event, 0.2, block=1)
        self.assertEqual(absent.item(), 0.)
        self.assertAlmostEqual(rank.item(), expected.item())
        actual_grad = torch.autograd.grad(rank, output, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, output)[0]
        np.testing.assert_allclose(actual_grad.numpy(), expected_grad.numpy())

    def test_weibull_crps_and_censored_evaluation(self):
        # An exponential scale of two has S(2)=exp(-1) and E[min(T,T')]=1.
        raw_shape = math.log(math.expm1(1. - 1e-8))
        output = double([[math.log(2.), raw_shape]] * 3)
        duration = np.array([1., 2., 2.])
        event = np.array([1, 1, 0])
        censoring = reverse_kaplan_meier(duration, event)
        np.testing.assert_allclose(censoring[1], [1., 0.])
        dist = SurvivalDistribution(output, fitted("weibull", censoring=censoring))
        np.testing.assert_allclose(dist.mean(), [2.] * 3)
        self.assertAlmostEqual(dist.crps(duration)[1], 3. - 4. * (1. - math.exp(-1)))
        report = Evaluator().evaluate(duration, [2., 2., 1e6], distribution=dist, censored=event == 0,
                                      metrics=["rmse", "nll", "crps", "survival_concordance",
                                               "integrated_brier_score", "rmsce"],
                                      evaluation_times=[0., 1.])
        self.assertEqual(report["sample_count"], 3)
        self.assertAlmostEqual(report["metrics"]["deterministic"]["rmse"]["value"], math.sqrt(.5))
        values = report["metrics"]["probabilistic"]
        self.assertEqual(values["survival_concordance"]["value"], 0.5)
        at_one = (math.exp(-1.) + 2. * (1. - math.exp(-.5)) ** 2) / 3
        self.assertAlmostEqual(values["integrated_brier_score"]["value"], at_one / 2)
        self.assertTrue(np.isnan(values["rmsce"]["value"]))


class SurvivalContractTest(unittest.TestCase):
    def setUp(self):
        self.windows = [np.arange(12, dtype=np.float32).reshape(1, 4, 3) / (10. + index)
                        for index in range(3)]
        self.targets = [SurvivalTarget.from_endpoint(index, 10, 11 + index, index % 2)
                        for index in range(3)]
        self.options = dict(epochs=1, batch_size=2, lr=.001, device="cpu")

    def test_asset_split_zero_events_and_raw_window_alignment(self):
        model = CoxPH(**self.options)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            model.fit(self.windows, self.targets, validation_data=(self.windows, self.targets))
        no_event = [SurvivalTarget(target.asset_id, target.landmark, target.duration, 0)
                    for target in self.targets]
        with self.assertRaisesRegex(ValueError, "requires observed failures"):
            model.fit(self.windows, no_event)
        raw = np.arange(18).reshape(6, 3)
        target = SurvivalTarget.from_endpoint("censored", np.arange(1, 6), 5, 0)
        paired = survival_split(raw[:5], target, 3, landmark=4)
        np.testing.assert_array_equal(paired["x"][0], raw[1:4])
        np.testing.assert_array_equal(paired["duration"], [1.])
        with self.assertRaisesRegex(ValueError, "align"):
            survival_split(raw, target, 3, landmark=4)
        with self.assertRaisesRegex(ValueError, "event must"):
            SurvivalTarget.from_endpoint("bad", [1.], 2., -1)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            SurvivalTarget("bad", [1., 2.], [3., 1.], 0)

    def test_external_and_ordered_projectors_and_unidentified_reports(self):

        class Vector(nn.Module):
            def forward(self, x):
                return x.mean(dim=1)

        encoder = Vector()
        external = nn.Linear(3, 2)
        model = DeepHit(bins=1, likelihood_weight=1., sigma=.1, encoder=encoder, projector=[external, nn.Tanh()],
                            representation_size=2, **self.options).fit(self.windows, self.targets)
        self.assertIs(model.network[0].projector.stages[0], external)
        forecast = model.predict(self.windows, self.targets)
        metrics = ["rmse", "crps", "picp", "nll"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "survival.pt"
            model.save_checkpoint(path)
            restored = DeepHit(bins=1, likelihood_weight=1., sigma=.1, encoder=Vector(), projector=[nn.Linear(3, 2), nn.Tanh()],
                                    representation_size=2, **self.options).load_checkpoint(path)
            np.testing.assert_allclose(restored.predict(self.windows)["y_pred"], forecast["y_pred"], rtol=0, atol=0)
            report = evaluate_predictions(**forecast, metrics=metrics, output_path=Path(directory) / "eval.json")
            self.assertIsNone(report["metrics"]["probabilistic"]["crps"]["value"])
            self.assertIsNotNone(report["metrics"]["probabilistic"]["nll"]["value"])
        bypass = WeibullRUL(encoder=Vector(), projector=None, representation_size=3,
                            **self.options).fit(self.windows, self.targets)
        self.assertEqual(bypass.network(torch.zeros(1, 4, 3)).shape, (1, 2))


if __name__ == "__main__":
    unittest.main()

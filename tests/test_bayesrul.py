"""Analytical, stochastic and lifecycle checks for BayesRUL."""
import itertools
import math
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from rulforge import evaluate_predictions, experiment, load_config, load_model
from rulforge.architectures.components.variational import VariationalAffine, WeightPosterior
from rulforge.data.partitions import SensorPartitions
from rulforge.evaluation.probabilistic import gaussian_moments
from rulforge.losses import build_loss
from rulforge.losses.variational import negative_weight_elbo, radial_gaussian_kl
from rulforge.models.bayesrul import GaussianRUL


METHODS = ("hnn", "mcd", "de", "lrt", "fo", "rad")
BACKBONES = ("linear", "conv", "conv2", "inception")


def synthetic():
    rng = np.random.RandomState(7)
    x = rng.normal(size=(12, 11, 18)).astype(np.float32)
    y = np.linspace(6., 1., len(x), dtype=np.float32)
    return SensorPartitions(*(([x[s]], [y[s]]) for s in (slice(0, 7), slice(7, 9), slice(9, 12))))


def make_run(method, backbone, partitions, **options):
    overrides = dict(epochs=1, batch_size=4, architectures=dict(encoder="bayesrul_" + backbone),
                     inference=dict(draws=2, predictive_samples=3))
    if method == "de":
        overrides["ensemble"] = dict(size=2)
    if method in ("lrt", "fo", "rad"):
        overrides["bayesrul"] = dict(posterior=dict(pretrain_epochs=0))
    return experiment("bayesrul_" + method, partitions=partitions,
                      device="cpu", seed=7, overrides=dict(overrides, **options))


class WeightUncertaintyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_gaussian_parameter_registration_and_kl(self):
        distribution = WeightPosterior(torch.tensor([-.25, .5]), .2)
        self.assertEqual(set(dict(distribution.named_parameters())), {"location", "rho"})
        self.assertTrue(torch.allclose(distribution.scale, torch.full((2,), .2)))
        prior_mean, prior_scale = .3, .8
        displacement = np.array([-.25, .5]) - prior_mean
        expected = (np.log(prior_scale / .2) + (.2 ** 2 + displacement ** 2) /
                    (2 * prior_scale ** 2) - .5).sum()
        self.assertAlmostEqual(distribution.kl(prior_mean, prior_scale).item(), expected, places=6)
        samples = distribution.rsample(20000)
        self.assertEqual(tuple(samples.shape), (20000, 2))
        self.assertTrue(torch.allclose(samples.mean(0), distribution.location, atol=.005))
        samples.mean().backward()
        self.assertIsNotNone(distribution.location.grad)
        self.assertIsNotNone(distribution.rho.grad)

    def test_radial_event_radius_coordinate_variance_kl_and_gradients(self):
        radial = WeightPosterior(torch.zeros(2, 3, dtype=torch.float64), .45, radial=True)
        samples = radial.rsample(30000)
        whitened = ((samples - radial.location) / radial.scale).reshape(30000, -1)
        radius = whitened.norm(p=2, dim=1)
        self.assertAlmostEqual(radius.mean().item(), math.sqrt(2 / math.pi), delta=.015)
        self.assertAlmostEqual(radius.pow(2).mean().item(), 1., delta=.025)
        np.testing.assert_allclose(whitened.detach().numpy().var(0), np.ones(6) / 6, atol=.01)
        self.assertGreater(radius.std().item(), .55)
        self.assertAlmostEqual(radial_gaussian_kl(torch.zeros(1), torch.ones(1), 0., 1.).item(), 0., places=6)
        expected = radial.kl(.3, 1.1).item()
        radius_nll = 0.5 * radius.pow(2) + 0.5 * math.log(math.pi / 2.)
        log_q = -radius_nll - math.log(math.pi ** 3) - 5 * radius.log() - radial.scale.log().sum()
        log_p = (-0.5 * ((samples - .3) / 1.1).pow(2)
                 - math.log(1.1 * math.sqrt(2 * math.pi))).reshape(30000, -1).sum(1)
        self.assertAlmostEqual((log_q - log_p).mean().item(), expected, delta=.08)
        kl_mc = torch.stack([radial.kl(.3, 1.1, "monte_carlo") for _ in range(2500)]).mean()
        self.assertAlmostEqual(kl_mc.item(), expected, delta=.06)
        (kl_mc + radial.kl(.3, 1.1) + samples[:10].sum()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in radial.parameters()))
        self.assertFalse(torch.equal(samples[0], samples[1]))

    def test_lrt_and_flipout_match_weight_sampling_marginal_moments(self):
        for build, shape in ((lambda: nn.Linear(3, 2), (5, 3)),
                             (lambda: nn.Conv1d(3, 2, 2, padding=1), (5, 3, 4)),
                             (lambda: nn.Conv2d(3, 2, (2, 2)), (5, 3, 3, 3))):
            x = torch.randn((1,) + shape[1:]).expand(shape).contiguous()
            for method in ("lrt", "fo"):
                with self.subTest(method=method, shape=shape):
                    layer = VariationalAffine(build(), method, .4)
                    mean, variance = layer.activation_moments(x)
                    with torch.no_grad():
                        layer.sampling = "weights"
                        weight_draws = torch.stack([layer(x)[0] for _ in range(1800)])
                        layer.sampling = None
                        draws = torch.stack([layer(x) for _ in range(1200)])
                    standard = variance.sqrt()
                    self.assertTrue(((weight_draws.mean(0) - mean[0]).abs() / standard[0]).max().item() < .10)
                    self.assertTrue(((weight_draws.var(0) / variance[0]) - 1.).abs().max().item() < .14)
                    self.assertTrue(((draws.mean(0) - mean).abs() / standard).max().item() < .14)
                    self.assertTrue(((draws.var(0) / variance) - 1.).abs().max().item() < .20)
                    residual = (draws - mean) / standard
                    self.assertLess((residual[:, 0] * residual[:, 1]).mean().abs().item(), .13)
                    layer(x).pow(2).mean().backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in layer.parameters()))

    def test_flipout_bias_is_independent_across_examples_and_shared_in_time(self):
        layer = VariationalAffine(nn.Conv1d(1, 2, 1), "fo", .6)
        x = torch.zeros(2000, 1, 4)
        y = layer(x).detach()
        self.assertTrue(torch.equal(y, y[:, :, 0:1].expand_as(y)))
        self.assertTrue(torch.allclose(y[:, :, 0].var(dim=0), torch.full((2,), .36), atol=.05))
        centered = y[:, 0, 0] - layer.bias.location[0]
        self.assertLess((centered[::2] * centered[1::2]).mean().abs().item(), .04)

    def test_elbo_scaling_and_nll_floor(self):
        nll, kl = torch.tensor(2.), torch.tensor(30.)
        for batch in (1, 4, 13):
            expected = ((100 / batch) * (batch * 2.) + 30.) / (100 * 30 * 18)
            self.assertAlmostEqual(negative_weight_elbo(nll, kl, 100, 30 * 18).item(), expected)
        loss = build_loss("gaussian_nll", min_scale=.001, full=False)
        sigma = torch.tensor([1e-9], requires_grad=True)
        result = loss(torch.ones(1), sigma, torch.zeros(1))
        self.assertAlmostEqual(result.item(), .5 * (math.log(1e-6) + 1e6), delta=.1)
        result.backward()
        self.assertTrue(torch.isfinite(sigma.grad).all().item())


class ForecastAndLifecycleTest(unittest.TestCase):
    def test_dropout_preserves_mixed_modes_and_evaluation_statistics(self):
        class Encoder(nn.Module):
            output_size, output_kind = 3, "vector"

            def __init__(self):
                super().__init__()
                self.norm = nn.BatchNorm1d(3)
                self.dropout = nn.Dropout(.7)

            def forward(self, x):
                return self.dropout(self.norm(x.mean(1)))

        encoder = Encoder()
        x = torch.linspace(-2, 3, steps=12).view(4, 1, 3).expand(4, 2, 3)
        model = GaussianRUL((2, 3), encoder=encoder, method="mcd")
        model.train()
        encoder.dropout.eval()
        before = [part.training for part in model.modules()]
        norm = encoder.norm.running_mean.clone()
        draws, std = model.predict_conditionals(x, draws=8)
        self.assertEqual(tuple(draws.shape), (8, 4, 1))
        self.assertGreater((draws - draws[0]).abs().sum().item(), 0.)
        self.assertTrue((std > 0).all().item())
        self.assertEqual(before, [part.training for part in model.modules()])
        self.assertTrue(torch.equal(norm, encoder.norm.running_mean))
        encoder.dropout.p = 0.
        same, _ = model.predict_conditionals(x, draws=4)
        self.assertTrue(torch.equal(same, same[0:1].expand_as(same)))
        hnn = GaussianRUL((2, 3), encoder="bayesrul_linear")
        self.assertEqual(hnn.predict_conditionals(x, draws=8)[0].size(0), 1)

    def test_population_sample_and_mixture_scores(self):
        loc, std = [[1, 10000000001.], [3, 10000000003.]], [[2, 2], [4, 4]]
        moments = gaussian_moments(loc, std)
        np.testing.assert_array_equal(moments["aleatoric_variance"], [10., 10.])
        np.testing.assert_array_equal(moments["epistemic_variance"], [1., 1.])
        np.testing.assert_allclose(moments["std"], [math.sqrt(11)] * 2)
        np.testing.assert_array_equal(gaussian_moments(loc, std, "sample")["total_variance"], [12., 12.])
        self.assertEqual(gaussian_moments([[1]], [[1]], "sample")["epistemic_variance"][0], 0.)
        prediction = dict(kind="gaussian_mixture", loc=[[-3.], [3.]], scale=[[1.], [1.]])
        args = dict(distribution=prediction, uncertainty=dict(variance_convention="sample"),
                    metrics=["nll", "rmsce", "sharpness", "bayesrul_nll", "nmpiw"])
        report = evaluate_predictions([0.], **args)
        self.assertAlmostEqual(report["metrics"]["probabilistic"]["sharpness"]["value"], math.sqrt(10.))
        self.assertIsNone(report["metrics"]["probabilistic"]["bayesrul_nll"]["value"])
        self.assertIsNone(report["metrics"]["probabilistic"]["nmpiw"]["value"])
        self.assertEqual(report["uncertainty"]["mean_total_variance"], 19.)
        approximation = evaluate_predictions([0.], evaluation_parameters=dict(gaussian_approximation=True), **args)
        self.assertEqual(approximation["predictive_distribution"]["scored_kind"], "gaussian")
        self.assertAlmostEqual(approximation["metrics"]["probabilistic"]["sharpness"]["value"], math.sqrt(19.))
        self.assertNotEqual(approximation["metrics"]["probabilistic"]["nll"]["value"],
                            report["metrics"]["probabilistic"]["nll"]["value"])
        calibrated = evaluate_predictions([0., 1.], distribution=dict(kind="gaussian", mean=[0., 1.], std=[1., 1.]),
                                          metrics=["rmsce"], evaluation_parameters=dict(calibration_bins=3))
        self.assertAlmostEqual(calibrated["metrics"]["probabilistic"]["rmsce"]["value"], math.sqrt(1.25 / 3.))

    def test_architecture_limits_and_readout(self):
        for shape, backbone, text in (((10, 18), "conv", "time >= 11"),
                                       ((11, 17), "conv", "sensors >= 18"),
                                       ((4, 3), "conv2", ">= 4"),
                                       ((7, 18), "conv2", ">= 8"),
                                       ((11, 17), "inception", "exactly 18")):
            dropout = .25 if shape[0] == 7 else 0.
            with self.assertRaisesRegex(ValueError, text):
                GaussianRUL(shape, encoder="bayesrul_" + backbone, dropout=dropout)
        corrected = GaussianRUL((8, 8), encoder="bayesrul_conv2", dropout=.25)
        self.assertEqual(corrected.encoder.output_size, 128)
        self.assertEqual(corrected.regressor.linear.in_features, 128)
        self.assertEqual(tuple(corrected(torch.zeros(2, 8, 8))[0].shape), (2, 1))
        for method in ("lrt", "fo", "rad"):
            with self.assertRaisesRegex(ValueError, "dropout=0"):
                GaussianRUL((8, 8), encoder="bayesrul_conv2", dropout=.25, method=method)

    def test_all_backbones_and_methods_fit_and_predict(self):
        partitions = synthetic()
        for method, backbone in itertools.product(METHODS, BACKBONES):
            with self.subTest(method=method, backbone=backbone):
                run = make_run(method, backbone, partitions)
                run.fit()
                prediction = run.predict()
                self.assertEqual(prediction["predictive_samples"].shape, (3, 3))
                self.assertEqual(prediction["y_pred"].shape, (3,))
                self.assertTrue(np.isfinite(prediction["uncertainty"]["std"]).all())
                if method == "hnn":
                    self.assertTrue(np.all(prediction["uncertainty"]["epistemic_variance"] == 0))
                else:
                    self.assertEqual(prediction["distribution"]["loc"].shape, (2, 3))
                self.assertEqual(run.evaluate(prediction=prediction)["sample_count"], 3)
                if method in ("lrt", "fo", "rad"):
                    posterior = [(name, p) for name, p in run.model.named_parameters() if name.endswith(".rho")]
                    self.assertTrue(posterior)
                    self.assertTrue(all(torch.isfinite(p.grad).all().item() for _, p in posterior))

    def test_pretraining_preserves_rho_and_checkpoint_round_trip(self):
        partitions = synthetic()
        run = make_run("rad", "linear", partitions, bayesrul=dict(
            posterior=dict(pretrain_epochs=1, radial_kl="monte_carlo")))
        before = {name: p.detach().clone() for name, p in run.model.named_parameters()}
        run.pretrain()
        parameters = dict(run.model.named_parameters())
        self.assertTrue(any(not torch.equal(before[name], p) for name, p in parameters.items()
                            if name.endswith(".location")))
        self.assertTrue(all(torch.equal(before[name], p) for name, p in parameters.items() if name.endswith(".rho")))
        run.fine_tune()
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/rad.pt"
            run.save_checkpoint(path)
            restored = load_model(path, partitions=partitions, device="cpu")
            self.assertEqual(run.history, restored.history)
            torch.manual_seed(9)
            first = run.predict()["distribution"]
            torch.manual_seed(9)
            second = restored.predict()["distribution"]
            np.testing.assert_array_equal(first["loc"], second["loc"])
            np.testing.assert_array_equal(first["scale"], second["scale"])

    def test_initialize_posterior_from_deterministic_backbone(self):
        options = load_config("bayesrul_lrt")["bayesrul"]["posterior"]
        x = torch.randn(2, 11, 18)
        source = GaussianRUL((11, 18), encoder="bayesrul_conv").eval()
        target = GaussianRUL((11, 18), encoder="bayesrul_conv", method="lrt", posterior=options)
        scales = {name: p.detach().clone() for name, p in target.named_parameters() if name.endswith(".rho")}
        target.initialize_posterior(source)
        for mean, fitted in zip(source(x), target.predict_conditionals(x, stochastic=False)):
            self.assertTrue(torch.equal(mean, fitted[0]))
        self.assertTrue(all(torch.equal(scales[name], p) for name, p in target.named_parameters()
                            if name in scales))

    def test_ensemble_parameter_optimizer_and_checkpoint_independence(self):
        partitions = synthetic()
        run = make_run("de", "linear", partitions)
        first, second = run.model.members
        self.assertEqual(run.model.seeds, (7, 8))
        self.assertTrue(all(a.data_ptr() != b.data_ptr() and not torch.equal(a, b)
                            for a, b in zip(first.parameters(), second.parameters())))
        factory = run.optimization_strategy.factory
        optimizers = []

        def record(parameters):
            optimizers.append(factory(parameters))
            return optimizers[-1]

        run.optimization_strategy.factory = record
        run.fit()
        self.assertEqual(len(optimizers), 2)
        states = [set(optimizer.state) for optimizer in optimizers]
        self.assertTrue(all(states))
        self.assertFalse(states[0] & states[1])
        self.assertEqual([member.device.type for member in (next(first.parameters()), next(second.parameters()))],
                         ["cpu", "cpu"])
        with tempfile.TemporaryDirectory() as folder:
            expected = run.predict()["distribution"]["loc"]
            paths = run.model.save_members(folder)
            other = make_run("de", "linear", partitions)
            other.model.load_members(paths)
            np.testing.assert_array_equal(other.predict()["distribution"]["loc"], expected)
            run.save_checkpoint(folder + "/ensemble.pt")
            restored = load_model(folder + "/ensemble.pt", partitions=partitions, device="cpu")
            np.testing.assert_array_equal(restored.predict()["distribution"]["loc"], expected)

    def test_preset_full_training_values_are_preserved(self):
        config = load_config("bayesrul_fo")
        self.assertEqual(config["bayesrul"]["posterior"]["training_draws"], 2)
        self.assertEqual(config["bayesrul"]["posterior"]["pretrain_epochs"], 5)
        self.assertEqual(config["optimizer"]["betas"], [.95, .999])
        self.assertEqual(config["epochs"], 500)
        self.assertEqual(load_config("bayesrul_mcd")["inference"]["draws"], 100)


if __name__ == "__main__":
    unittest.main()

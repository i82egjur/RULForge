"""Controlled checks for model operations migrated to the native benchmark."""
import unittest

import numpy as np
import torch

from rulforge.trainers.prediction import fit_latent_readout
from rulforge.models.rvae_nahuel import NahuelRVAE


class NativeReadoutTest(unittest.TestCase):
    def test_least_squares_matches_archived_sklearn_readout(self):
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import minmax_scale

        rng = np.random.RandomState(5)
        train, test = rng.normal(size=(12, 4)).astype(np.float32), rng.normal(size=(5, 4)).astype(np.float32)
        targets = rng.normal(size=12)
        for rank in ("full", "one", "zero", "underdetermined"):
            with self.subTest(rank=rank):
                x, test_x = train.copy(), test.copy()
                if rank == "one":
                    x[:, 1:] = x[:, :1] * np.arange(2, 5)
                    test_x[:, 1:] = test_x[:, :1] * np.arange(2, 5)
                if rank == "zero":
                    x[:] = 1.
                if rank == "underdetermined":
                    x = x[:3]
                t = targets[:len(x)]
                weight, bias = fit_latent_readout(torch.from_numpy(x), torch.from_numpy(t))
                old = LinearRegression().fit(x, minmax_scale(t))
                expected = old.predict(test_x)
                actual = torch.from_numpy(test_x).mv(weight) + bias
                np.testing.assert_allclose(actual.numpy(), expected, atol=2e-5, rtol=2e-5)


class NahuelMigrationTest(unittest.TestCase):
    def test_initializer_and_prediction_contract(self):
        model = NahuelRVAE(3, hidden_dim=5, latent_dim=2)
        inputs = torch.zeros(4, 6, 3)
        self.assertEqual(model(inputs).shape, (4, 1))
        self.assertEqual(model(inputs, n_samples=50).shape, (50, 4, 1))
        for suffix in ("", "_reverse"):
            recurrent = getattr(model.lstm, "weight_hh_l0" + suffix)
            identity = recurrent.t().mm(recurrent).detach().numpy()
            np.testing.assert_allclose(identity, np.eye(5), atol=5e-7)
            bias = getattr(model.lstm, "bias_ih_l0" + suffix)
            np.testing.assert_array_equal(bias.detach().numpy(), np.repeat([0., 1., 0., 0.], 5))
            extra = getattr(model.lstm, "bias_hh_l0" + suffix)
            self.assertFalse(extra.requires_grad)
            self.assertEqual(extra.abs().sum().item(), 0.)

class SharedObjectiveTest(unittest.TestCase):
    def test_gaussian_objectives_match_retired_expressions_and_gradients(self):
        import math
        from rulforge.losses.probabilistic import gaussian_crps, gaussian_nll

        mean = torch.tensor([0.3, -0.1, 0.8], requires_grad=True)
        std = torch.tensor([0.1, 0.5, 0.3], requires_grad=True)
        target = torch.tensor([0.2, 0.2, 1.0])
        residual = (target - mean) / std
        reference_nll = (std.log() + 0.5 * residual.pow(2) + 0.5 * math.log(2. * math.pi)).mean()
        reference_crps = (std * (residual * torch.erf(residual / math.sqrt(2.))
                                + math.sqrt(2. / math.pi) * (-0.5 * residual.pow(2)).exp()
                                - 1. / math.sqrt(math.pi))).mean()
        for actual, expected in ((gaussian_nll(mean, std, target), reference_nll),
                                 (gaussian_crps(mean, std, target).mean(), reference_crps)):
            self.assertAlmostEqual(actual.item(), expected.item(), places=6)
            actual_gradients = torch.autograd.grad(actual, (mean, std), retain_graph=True)
            expected_gradients = torch.autograd.grad(expected, (mean, std), retain_graph=True)
            for grad, reference in zip(actual_gradients, expected_gradients):
                np.testing.assert_allclose(grad.numpy(), reference.numpy(), atol=3e-7)

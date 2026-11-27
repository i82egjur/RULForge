"""Numerical references for PyTorch 1.0.1 compatibility migrations."""
import unittest

import numpy as np
from scipy.signal import hilbert
import torch
from torch.nn import functional as F

from tools._legacy_metrics import distribution_metrics
from rulforge.data.features import FeatureExtractor, hilbert_envelope
from rulforge.architectures.encoders.rbm import ConvolutionalRBM
from rulforge.losses.transport import sinkhorn_divergence, tuplet_gap


class SpectralTest(unittest.TestCase):
    def test_hilbert_agrees_with_scipy_on_even_and_odd_signals(self):
        for n in (7, 8):
            raw = np.random.RandomState(n).normal(size=(3, n))
            x = torch.from_numpy(raw)
            np.testing.assert_allclose(hilbert_envelope(x).numpy(),
                                       np.abs(hilbert(raw)), atol=1e-12)

    def test_constant_vibration_features_are_finite(self):
        features = FeatureExtractor(patch_size=8)(torch.zeros(2, 24, 3))
        self.assertEqual(tuple(features.shape), (2, 3, 33))
        self.assertTrue(torch.isfinite(features).all().item())

    def test_stft_magnitude_and_gradient(self):
        raw = np.random.RandomState(3).normal(size=(2, 16))
        x = torch.tensor(raw, dtype=torch.double, requires_grad=True)
        width = 8
        padded = np.pad(raw, ((0, 0), (width // 2, width // 2)), mode="reflect")
        window = np.hanning(width + 1)[:-1]
        frames = [padded[:, start:start + width] * window for start in range(0, 17, width)]
        expected = np.stack([np.abs(np.fft.rfft(frame)) for frame in frames], axis=-1)
        actual = FeatureExtractor(["stft_magnitude"], patch_size=16, stft_frame=width)(x.unsqueeze(-1))
        actual = actual.reshape(2, expected.shape[1], expected.shape[2])
        np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-12)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())


class SinkhornTest(unittest.TestCase):
    def test_debiased_transport_matches_two_atom_closed_form(self):
        x = torch.tensor([[-0.1], [0.1]], dtype=torch.double)
        y = torch.tensor([[-0.2], [0.2]], dtype=torch.double)
        eps = 0.05 ** 2

        def exact_two_atom(a, b):
            same, cross = (a - b) ** 2 / 2, (a + b) ** 2 / 2
            return -eps * (np.logaddexp(-same / eps, -cross / eps) - np.log(2.))

        expected = exact_two_atom(.1, .2) - (exact_two_atom(.1, .1) + exact_two_atom(.2, .2)) / 2
        self.assertAlmostEqual(sinkhorn_divergence(x, y).item(), expected, places=10)
        self.assertAlmostEqual(sinkhorn_divergence(x, x).item(), 0., places=10)
        self.assertAlmostEqual(sinkhorn_divergence(x, y).item(),
                               sinkhorn_divergence(y, x).item(), places=9)

    def test_transport_envelope_gradient_matches_finite_difference(self):
        x = torch.tensor([-0.12, 0.03, 0.09], dtype=torch.double, requires_grad=True)
        y = torch.tensor([-0.10, -0.02, 0.1, 0.16], dtype=torch.double)
        sinkhorn_divergence(x, y).backward()
        delta = x.detach().new_zeros(3)
        for i in range(len(x)):
            delta[i] = 1e-5
            plus = sinkhorn_divergence(x.detach() + delta, y).item()
            minus = sinkhorn_divergence(x.detach() - delta, y).item()
            self.assertAlmostEqual(x.grad[i].item(), (plus - minus) / (2e-5), places=5)
            delta[i] = 0.

    def test_scalar_gap_loss_pairs_each_gap_with_its_own_score(self):
        ages = torch.tensor([0., 0.3, 0.7])
        self.assertEqual(tuplet_gap(ages, ages, [[0, 1, 2]], margin=0.1).item(), 0.)


class RBMTest(unittest.TestCase):
    def test_conditional_and_phase_gradient_match_direct_convolution(self):
        rbm = ConvolutionalRBM(1, 1).double()
        visible = torch.tensor([[[1., 2., 3., 4.]]], dtype=torch.double)
        hidden = torch.tensor([[[0.5, 1.5]]], dtype=torch.double)
        with torch.no_grad():
            rbm.interaction.weight.copy_(torch.tensor([[[.1, .2, .3]]]))
        outgoing = F.conv1d(visible, rbm.interaction.weight)
        expected_hidden = F.relu(outgoing + torch.sigmoid(outgoing))
        np.testing.assert_allclose(rbm.hidden_sample(visible).detach().numpy(), expected_hidden.detach().numpy())
        noise = torch.ones_like(visible)
        expected_visible = F.conv_transpose1d(hidden, rbm.interaction.weight) * np.exp(2.) + np.e
        np.testing.assert_allclose(rbm.visible_sample(hidden, noise).detach().numpy(), expected_visible.detach().numpy())
        rbm.phase_statistics(visible, hidden).backward()
        np.testing.assert_allclose(rbm.interaction.weight.grad.numpy(), [[[3.5, 5.5, 7.5]]])
        self.assertEqual(rbm.visible_bias.grad.item(), 2.5)
        self.assertEqual(rbm.hidden_bias.grad.item(), 1.)


class PredictionIntervalTest(unittest.TestCase):
    def test_gaussian_intervals_and_positive_scale(self):
        y = np.array([-1.7, 1.7])
        mean, std = np.zeros(2), np.ones(2)
        metrics = distribution_metrics(y, mean=mean, std=std)
        self.assertEqual(metrics["picp_90"], 0.)
        self.assertEqual(metrics["picp"], 1.)
        self.assertAlmostEqual(metrics["mpiw_90"], 3.2897072539029444)
        self.assertAlmostEqual(metrics["nmpiw_90"], metrics["mpiw_90"] / 3.4)
        with self.assertRaisesRegex(ValueError, "positive scales"):
            distribution_metrics(y, mean=mean, std=np.zeros(2))


if __name__ == "__main__":
    unittest.main()

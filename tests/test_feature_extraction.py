import unittest

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
import torch

from tools._legacy_metrics import phm2012_metrics
from rulforge.data.features import AVAILABLE_FEATURES, DEFAULT_FEATURES, FeatureExtractor


class FeatureExtractionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(984)

    def test_default_matches_original_patch_statistics(self):
        for length, channels in ((2560, 2), (137, 5), (64, 1)):
            raw = self.rng.normal(size=(3, length, channels)).astype(np.float32)
            raw[0, :, 0] = 0.
            x = torch.from_numpy(raw)
            patches = (length + 63) // 64
            samples = np.pad(raw.astype(np.float64), ((0, 0), (0, patches * 64 - length), (0, 0)))
            samples = samples.reshape(3, patches, 64, channels).transpose(0, 1, 3, 2)
            eps = 1e-8
            mean = samples.mean(axis=-1)
            centered = samples - mean[..., None]
            absolute = np.abs(samples)
            std = np.maximum(samples.std(axis=-1), eps)
            msra = np.sqrt(absolute).mean(axis=-1) ** 2 + eps
            rms = np.sqrt((samples ** 2).mean(axis=-1) + eps)
            peak = absolute.max(axis=-1)
            mean_absolute = np.maximum(absolute.mean(axis=-1), eps)
            expected = np.stack([
                mean, std, msra, rms, np.ptp(samples, axis=-1),
                (centered ** 3).mean(axis=-1) / (std ** 3 + eps),
                (centered ** 4).mean(axis=-1) / (std ** 4 + eps) - 3.,
                peak / (rms + eps), peak / (msra + eps),
                rms / (mean_absolute + eps), peak / (mean_absolute + eps),
            ], axis=-1).reshape(3, patches, channels * 11)
            self.assertEqual(len(DEFAULT_FEATURES), 11)
            np.testing.assert_allclose(FeatureExtractor()(x).numpy(), expected, rtol=1e-5, atol=6e-6)

    def test_every_feature_random_and_constant(self):
        for name in AVAILABLE_FEATURES:
            with self.subTest(feature=name):
                extractor = FeatureExtractor([name], sampling_rate=25600, band=(100, 1000))
                for signal in (torch.randn(2, 130, 3), torch.ones(2, 130, 3), torch.zeros(2, 130, 3)):
                    signal.requires_grad_()
                    output = extractor(signal)
                    self.assertEqual(tuple(output.shape), (2, *extractor.output_shape(130, 3)))
                    self.assertTrue(torch.isfinite(output).all().item())
                    if output.requires_grad:
                        output.sum().backward()
                        self.assertTrue(torch.isfinite(signal.grad).all().item())

    def test_multichannel_subsets_keep_requested_order(self):
        raw = self.rng.normal(size=(2, 129, 3))
        inputs = torch.from_numpy(raw)
        for names in (("peak_frequency", "mean", "rms"),
                      ("envelope_mean", "band_energy_ratio", "stft_magnitude"),
                      ("mean", "cumulative_mean", "log_rms", "spectral_energy_difference")):
            with self.subTest(features=names):
                extractor = FeatureExtractor(names, sampling_rate=25600, band=(100, 1000))
                separate = [FeatureExtractor([name], sampling_rate=25600, band=(100, 1000))(inputs).view(2, 3, 3, -1) for name in names]
                expected = torch.cat(separate, dim=-1).view_as(extractor(inputs))
                self.assertTrue(torch.equal(extractor(inputs), expected))
        with self.assertRaises(ValueError):
            FeatureExtractor(["not_a_feature"])
        with self.assertRaises(ValueError):
            FeatureExtractor(["mean", "mean"])

    def test_bearing_statistics_match_numpy_and_scipy(self):
        for size in (65, 128, 2560):
            raw = self.rng.normal(size=(4, size, 2))
            x = torch.from_numpy(raw)
            names = ("spectral_centroid", "peak_frequency", "envelope_mean", "band_energy_ratio")
            extractor = FeatureExtractor(names, patch_size=size, sampling_rate=25600, band=(100, 1000))
            freqs = np.fft.rfftfreq(size, 1. / 25600.)
            mag = np.abs(np.fft.rfft(raw, axis=1))
            centroid = (mag * freqs[None, :, None]).sum(axis=1) / (mag.sum(axis=1) + 1e-8)
            peak = freqs[mag.argmax(axis=1)]
            envelope = np.abs(hilbert(raw, axis=1)).mean(axis=1)
            b, a = butter(4, [100 / 12800., 1000 / 12800.], btype="band")
            filtered = filtfilt(b, a, raw, axis=1)
            ratio = (filtered ** 2).sum(axis=1) / ((raw ** 2).sum(axis=1) + 1e-8)
            expected = np.stack([centroid, peak, envelope, ratio], axis=-1).reshape(4, 1, -1)
            np.testing.assert_allclose(extractor(x).numpy(), expected, atol=5e-6, rtol=5e-5)

    def test_short_windows_and_patch_end_alignment(self):
        x = torch.zeros(1, 3, 2, requires_grad=True)
        extractor = FeatureExtractor(["sample_std", "band_energy_ratio", "median"], patch_size=1,
                                     sampling_rate=25600, band=(100, 1000))
        y = extractor(x)
        self.assertEqual(tuple(y.shape), (1, 3, 6))
        y.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))
        patch_end = FeatureExtractor(["mean"], patch_size=3).patch_end_values(torch.arange(8))
        self.assertTrue(torch.equal(patch_end, torch.tensor([2, 5, 7])))

    def test_multi_stage_models_extract_once(self):
        from rulforge.components.direct_regression.variational.recurrent_network import BayesianRUL
        from rulforge.methods.representation_learning.generative.cvae.cvae import CVAERUL
        from rulforge.methods.representation_learning.generative.adversarial.gan.gan import SRGANRUL
        from rulforge.components.direct_regression.architectures.recurrent.lstm import LSTM

        extractor = FeatureExtractor(["mean"], patch_size=4)
        calls = []
        extractor.register_forward_hook(lambda module, inputs, output: calls.append(tuple(output.shape)))
        x = torch.randn(3, 12, 2)
        LSTM(2)(x)
        self.assertEqual(calls, [])
        LSTM(2, feature_extractor=extractor)(x)
        self.assertEqual(calls, [(3, 3, 2)])
        calls.clear()
        BayesianRUL(2, 12, feature_extractor=extractor)(x, n_samples=4)
        self.assertEqual(calls, [(3, 3, 2)])
        calls.clear()
        vae = CVAERUL(2, feature_extractor=extractor)
        reconstruction, _, _, target = vae.reconstruct(x, sample=False, return_target=True)
        self.assertEqual(reconstruction.shape, target.shape)
        self.assertEqual(calls, [(3, 3, 2)])
        calls.clear()
        gan = SRGANRUL(2, 12, feature_extractor=extractor)
        generated = gan.generator(torch.randn(3, gan.generator.noise_dim), torch.ones(3))
        gan.discriminator(generated, extracted=True)
        self.assertEqual(calls, [])
        gan(x.transpose(1, 2))
        self.assertEqual(calls, [(3, 3, 2)])

    def test_gan_generated_features_skip_extraction_and_keep_gradients(self):
        from rulforge.methods.representation_learning.generative.adversarial.gan.gan import SRGANRUL

        for channels_first in (True, False):
            with self.subTest(channels_first=channels_first):
                extractor = FeatureExtractor(["mean"], patch_size=4)
                calls = []
                extractor.register_forward_hook(lambda *args: calls.append(1))
                gan = SRGANRUL(2, 12, channels_first=channels_first, feature_extractor=extractor)
                discriminator = gan.discriminator
                real = discriminator.input_layout(torch.randn(3, 12, 2))
                _, embedding, prepared = discriminator(real, return_input=True)
                self.assertTrue(torch.equal(embedding, discriminator.features(prepared, extracted=True)))
                noise = torch.randn(3, gan.generator.noise_dim)
                generated = gan.generator(noise, torch.rand(3))
                discriminator.features(generated, extracted=True).sum().backward()
                self.assertGreater(gan.generator.net[0].weight.grad.abs().sum().item(), 0.)
                self.assertEqual(calls, [1])

    def test_public_dispatch_constructs_and_injects_named_features(self):
        from tools._legacy import train_method

        inputs = torch.randn(3, 13, 5)
        labels = torch.ones(3)
        loader = [(inputs, labels)]
        model = train_method(loader, loader, loader, "lstm", load_architecture=True,
                             feature_extractor={"features": ["mean", "raw_rms"], "patch_size": 4})
        self.assertEqual(model.encoder.layers[0].input_size, 10)
        self.assertEqual(tuple(model(inputs).shape), (3,))

    def test_partial_patch_padding_mask_keeps_any_valid_sample(self):
        extractor = FeatureExtractor(["mean"], patch_size=3)
        raw_mask = torch.tensor([[1, 1, 1, 0, 1, 1, 0, 1]], dtype=torch.uint8)
        np.testing.assert_array_equal(extractor.patch_padding_mask(raw_mask).numpy(), [[1, 0, 0]])

    def test_phm2012_score_uses_official_asymmetry(self):
        metrics = phm2012_metrics([100., 100., 100.], [80., 110., 100.])
        self.assertAlmostEqual(metrics["phm2012_score"], (0.5 + 0.25 + 1.) / 3.)


if __name__ == "__main__":
    unittest.main()

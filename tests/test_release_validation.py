"""Regression tests for validation-free fitting."""
import unittest

import numpy as np

from rulforge.data.features import FeatureExtractor
from rulforge.methods import DirectRegression


class ValidationPolicyTest(unittest.TestCase):
    def test_validation_scoring_requires_an_explicit_holdout(self):
        rng = np.random.RandomState(3)
        train = rng.normal(size=(8, 4, 2)).astype(np.float32)
        valid = rng.normal(size=(4, 4, 2)).astype(np.float32)
        y = np.arange(8, 0, -1, dtype=np.float32)
        model = DirectRegression(epochs=2, batch_size=4, device="cpu")
        model.fit(train, y)
        self.assertEqual([row["validation"] for row in model.history], [None, None])
        model.fit(train, y, validation_data=(valid, y[:4]))
        self.assertTrue(all(row["validation"] is not None for row in model.history))

    def test_physical_frequency_features_require_metadata(self):
        with self.assertRaisesRegex(ValueError, "sampling_rate"):
            FeatureExtractor(["cumulative_peak_frequency"])
        with self.assertRaisesRegex(ValueError, "Band edges"):
            FeatureExtractor(["band_energy_ratio"], sampling_rate=25600)
        self.assertIsNone(FeatureExtractor(["stft_magnitude"]).sampling_rate)

"""Regression tests for validation-free fitting."""
import unittest

import numpy as np

from rulforge.data import SensorPartitions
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

    def test_estimators_ignore_experiment_test_split(self):
        class UnreadableTest:
            def __iter__(self):
                raise AssertionError("The estimator accessed the test split")

        rng = np.random.RandomState(9)
        train = ([rng.normal(size=(8, 4, 2)).astype(np.float32)],
                 [np.arange(7, -1, -1, dtype=np.float32)])
        valid = ([rng.normal(size=(4, 4, 2)).astype(np.float32)], [train[1][0][-4:]])
        data = SensorPartitions(train, valid, valid)
        data.test = UnreadableTest()
        model = DirectRegression(epochs=1, batch_size=4, device="cpu").fit(data)
        self.assertNotIn("y_true", model.predict(valid[0]))
        result = model.evaluate(*valid, metrics=["rmse"])
        self.assertEqual(result["metrics"]["deterministic"]["rmse"]["status"], "ok")

    def test_cnn_and_inception_aliases_resolve_historical_presets(self):
        self.assertEqual(DirectRegression(model="cnn")._preset,
                         DirectRegression(model="vae")._preset)
        self.assertEqual(DirectRegression(model="inception_time")._preset,
                         DirectRegression(model="InceptionTime")._preset)

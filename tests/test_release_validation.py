"""Regression tests for validation-free fitting."""
import unittest

import numpy as np

from rulforge.data import SensorPartitions
from rulforge.data.features import FeatureExtractor
from rulforge import methods
from rulforge.methods import CBHRL, KIDM, RVAE, USL, DirectRegression, KoopmanVAE, Similarity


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
        self.assertEqual(DirectRegression(architecture="cnn")._preset,
                         DirectRegression(architecture="vae")._preset)
        self.assertEqual(DirectRegression(architecture="inception_time")._preset,
                         DirectRegression(architecture="InceptionTime")._preset)

    def test_public_estimators_can_be_constructed(self):
        survival = dict(epochs=1, batch_size=4, lr=0.001)
        required = {
            "CoxPH": survival,
            "DeepHit": dict(survival, bins=8, likelihood_weight=0.5, sigma=0.1),
            "DiscreteWeibullRUL": survival,
            "WeibullRUL": survival,
        }
        for name in methods.__all__:
            with self.subTest(method=name):
                cls = getattr(methods, name)
                self.assertIsInstance(cls(**required.get(name, {})), cls)

    def test_constructor_aliases_preserve_preset_configuration(self):
        for estimator, canonical, legacy, value in (
            (RVAE, "encoder_first_lstm_hidden_dim", "num_hidden_1_lstm", 12),
            (KoopmanVAE, "encoder_second_lstm_hidden_dim", "num_hidden2_lstm", 13),
            (Similarity, "time_step", "delta_T", 2),
            (USL, "anchor_weight", "alpha_A", 0.4),
            (KIDM, "observable_dim", "obsdim", 10),
            (CBHRL, "regressor_dropout", "reg_dropout", 0.2),
        ):
            with self.subTest(method=estimator.__name__, parameter=canonical):
                old = estimator(**{legacy: value})
                current = estimator(**{canonical: value})
                self.assertEqual(old._config, current._config)
                with self.assertRaisesRegex(ValueError, "conflicting values"):
                    estimator(**{legacy: value, canonical: value * 2})

    def test_variational_batches_discard_hidden_failure_labels(self):
        from rulforge.data.sampling.rvae import variational_windows

        features = [np.zeros((3, 2, 1))]
        observed = ([features[0][:1]], [np.array([4.0])])
        mask = [np.array([False, True, True])]
        for hidden in ([800.0, 900.0], [np.nan, np.inf]):
            splits, flags, lengths, scale = variational_windows(
                (features, [np.array([4.0, *hidden])]), observed, observed,
                False, 40, censored_masks=mask)
            np.testing.assert_array_equal(splits[0][1], [1.0, 0.0, 0.0])
            np.testing.assert_array_equal(flags, mask[0])
            self.assertEqual(lengths, [3])
            self.assertEqual(scale, 4.0)

    def test_partial_run_targets_do_not_set_supervised_scale(self):
        from rulforge.components.representation_learning.generative.adversarial.sampling import preprocess_gan
        from rulforge.data.sampling.cvae import preprocess_contrastive

        features = [np.zeros((3, 2, 1)), np.ones((3, 2, 1))]
        labelled = np.array([4.0, 2.0, 0.0])
        held_out = ([features[0]], [labelled])
        for hidden_labels in (np.array([60.0, 59.0, 58.0]), np.array([np.nan, np.inf, np.nan])):
            train = (features, [labelled, hidden_labels])
            masks = [np.zeros(3, dtype=bool), np.ones(3, dtype=bool)]
            self.assertEqual(preprocess_gan(*train, *held_out, *held_out,
                                            batch_size=2, k_neighbors=1, censored_masks=masks)[-1], 4.0)
        self.assertEqual(preprocess_contrastive(features, [labelled, np.array([60.0, 59.0, 58.0])],
                                               *held_out, *held_out, batch_size=2)[-1], 4.0)

    def test_readers_reject_assets_repeated_across_splits(self):
        from benchmarks.datasets.readers.cnc_milling import CNCMillingReader
        from benchmarks.datasets.readers.femto import FemtoReader
        from benchmarks.datasets.readers.milling import MillingReader
        from benchmarks.datasets.readers.milling_phm import MillingPHM
        from benchmarks.datasets.readers.ncmapss import NCmapssReader
        from benchmarks.datasets.readers.xjtu_sy import XjtuSyReader

        overlapping = {"dev": [1], "val": [2], "test": [1]}
        for cls, options in (
            (CNCMillingReader, {}),
            (FemtoReader, {"fd": 1}),
            (MillingReader, {}),
            (MillingPHM, {"fd": 1}),
            (NCmapssReader, {"fd": 1}),
            (XjtuSyReader, {"fd": 1}),
        ):
            with self.subTest(reader=cls.__name__):
                with self.assertRaisesRegex(ValueError, "Asset 1 occurs more than once"):
                    cls(run_split_dist=overlapping, **options)

    def test_temporal_diffusion_uses_only_observation_gaps_for_unlabelled_runs(self):
        from tools._temporal_data import preprocess_temporal_loss

        labelled = ([np.zeros((6, 4, 2), dtype=np.float32)], [np.arange(5, -1, -1)])
        hidden = np.ones((8, 4, 2), dtype=np.float32)
        (regression, temporal), _, _, scale = preprocess_temporal_loss(
            *labelled, *labelled, *labelled, batch_size=2, unlabelled=[hidden])
        self.assertEqual(len(regression.dataset), 6)
        self.assertEqual(len(temporal.dataset), 14)
        signal, coordinate, initial_rul, observed_time, asset = temporal.dataset[8]
        np.testing.assert_array_equal(signal.numpy(), hidden[2])
        self.assertEqual(asset, 1)
        self.assertTrue(np.isnan(initial_rul.item()))
        self.assertAlmostEqual(coordinate.item(), -2.0 / scale)
        self.assertAlmostEqual(observed_time.item(), 2.0 / scale)

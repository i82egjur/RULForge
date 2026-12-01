from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tools._legacy_metrics import distribution_metrics, evaluate_batches, point_metrics
from rulforge.core.tensors import paired_vectors
from rulforge.core.training.checkpoint import snapshot_state
from tools._legacy import fit_supervised


class MetricsTest(unittest.TestCase):
    def test_nasa_score_uses_asymmetric_penalties_in_original_units(self):
        targets = np.array([100., 100., 100.])
        predictions = np.array([87., 110., 100.])
        metrics = point_metrics(targets, predictions)
        self.assertAlmostEqual(metrics["nasa_score"], 2 * np.expm1(1.0))
        self.assertAlmostEqual(metrics["rmse"], np.sqrt((13 ** 2 + 10 ** 2) / 3))

    def test_nasa_overflow_preserves_rmse_and_log_score(self):
        metrics = point_metrics([0.], [10_000.])
        self.assertIsNone(metrics["nasa_score"])
        self.assertEqual(metrics["rmse"], 10_000.)
        self.assertAlmostEqual(metrics["log_nasa_score"], 1000.)

    def test_empirical_crps_matches_quadratic_reference(self):
        targets = np.array([2., 3.])
        draws = np.array([[1., 2.], [3., 5.], [2., 5.]])
        expected = (np.abs(draws - targets).mean()
                    - 0.5 * np.abs(draws[:, None] - draws[None, :]).mean())
        self.assertAlmostEqual(distribution_metrics(targets, samples=draws)["crps"], expected)

    def test_single_component_mixture_agrees_with_gaussian(self):
        mean, sigma, y = np.array([3.]), np.array([1.25]), np.array([2.])
        gaussian = distribution_metrics(y, mean=mean, std=sigma)
        mixture = distribution_metrics(y, mean=mean, std=sigma,
                                       mixture=(mean[None, :], sigma[None, :]))
        for key in gaussian:
            self.assertAlmostEqual(gaussian[key], mixture[key], places=8)

    def test_partition_order_and_shape_are_checked(self):
        loader = [(torch.tensor([[1.], [2.]]), torch.tensor([1., 2.]))]
        with self.assertRaisesRegex(ValueError, "official terminal"):
            evaluate_batches("lstm", torch.nn.Sequential(), loader, 1., "cpu",
                             official_targets=np.array([2., 1.]))
        with self.assertRaisesRegex(ValueError, "one prediction per target"):
            paired_vectors(torch.zeros(2, 2), torch.zeros(2))


class TrainingTest(unittest.TestCase):
    def test_best_checkpoint_is_restored_and_scheduler_receives_epochs(self):
        features = torch.tensor([[0.], [1.]])
        loader = DataLoader(TensorDataset(features, features[:, 0]), batch_size=2)
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        states = []
        scores = iter([2.0, 1.0, 3.0])

        def validate(candidate):
            states.append(snapshot_state(candidate))
            return next(scores)

        def batch_loss(candidate, x, y):
            prediction, y = paired_vectors(candidate(x), y)
            return (prediction - y).pow(2).mean()

        result = fit_supervised(model, loader, validate, batch_loss, optimizer, "cpu",
                                epochs=3, patience=3, scheduler=scheduler)
        for name, value in result.state_dict().items():
            self.assertTrue(torch.equal(value, states[1][name]))
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.25 * 0.5 ** scheduler.last_epoch)

    def test_vae_rmse_has_a_finite_gradient_at_zero(self):
        from rulforge.components.generic.losses.squared_error import SquaredErrorLoss
        predictions = torch.zeros(2, requires_grad=True)
        loss = SquaredErrorLoss(norm=True)(predictions, torch.zeros(2))
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(torch.equal(predictions.grad, torch.zeros(2)))

    def test_public_dispatch_never_passes_the_holdout_to_lstm(self):
        from tools._legacy import train_method

        class Holdout:
            def __iter__(self):
                raise AssertionError("Fitting consumed the test loader")

        x = torch.randn(4, 6, 3)
        y = torch.rand(4)
        train = [(x, y)]
        holdout = Holdout()
        model = train_method(train, train, holdout, "lstm", scaler_RUL=1.,
                             config={"epochs": 1}, random_seed=3)
        self.assertIsInstance(model, torch.nn.Module)

    def test_graph_preprocessing_has_a_distinct_validation_partition(self):
        from rulforge.data.sampling.gnn_preprocess import preprocessing_fcstgnn

        x_train = [np.full((2, 30, 14), 1)]
        x_val = [np.full((1, 30, 14), 2)]
        x_test = [np.full((1, 30, 14), 3)]
        train, val, test, scale = preprocessing_fcstgnn(
            x_train, [np.array([9., 1.])], x_val, [np.array([18.])], x_test, [np.array([27.])])
        self.assertEqual(scale, 9.)
        np.testing.assert_array_equal(val["samples"], x_val[0])
        np.testing.assert_array_equal(test["samples"], x_test[0])
        self.assertEqual(val["labels"].item(), 2.)
        self.assertEqual(test["labels"].item(), 3.)
        self.assertEqual(train["samples"].shape[0], 2)


class RegistryTest(unittest.TestCase):
    def test_registry_loads_all_active_entries_and_configs(self):
        from rulforge.configs import load_config
        from rulforge.methods.direct_regression.deterministic.direct_regression import _GRAPH_NETWORKS as ACTIVE_GRAPHS
        from rulforge.configs import PRESET_NAMES as ACTIVE_MODELS
        from rulforge.data.sampling import build_sampling

        removed = {"MSWRLRCN", "MultiScaleConvolutional", "MultiTaskRUL",
                   "XiangQiangJianQiao", "XCM"}
        self.assertTrue(removed.isdisjoint(ACTIVE_MODELS))
        self.assertTrue({"bayesrul_" + name for name in ("hnn", "mcd", "de", "lrt", "fo", "rad")}
                        .issubset(ACTIVE_MODELS))
        for method in ACTIVE_MODELS:
            with self.subTest(method=method):
                config = load_config(method)
                self.assertTrue(callable(build_sampling(config["training"]["sampling"], config, None)))
        self.assertTrue(all(load_config(name)["training"]["sampling"] == "graph" for name in ACTIVE_GRAPHS))

    def test_graph_loader_keeps_terminal_order_and_sensor_axis(self):
        from rulforge.data.sampling.gnn_preprocess import graph_loader

        windows = np.arange(60, dtype=np.float32).reshape(3, 10, 2)
        targets = np.array([4., 1., 8.], dtype=np.float32)
        batches = list(graph_loader(windows, targets, batch_size=2))
        self.assertEqual([len(x) for x, _ in batches], [2, 1])
        self.assertTrue(torch.equal(torch.cat([x for x, _ in batches]),
                                    torch.from_numpy(windows).transpose(1, 2)))
        self.assertTrue(torch.equal(torch.cat([y for _, y in batches]).reshape(-1),
                                    torch.from_numpy(targets)))
        wide = windows.transpose(0, 2, 1).copy()
        x, _ = next(iter(graph_loader(wide, targets, batch_size=3)))
        self.assertTrue(torch.equal(x, torch.from_numpy(wide).transpose(1, 2)))

    def test_optional_exponential_smoothing_uses_normalized_weights(self):
        from rulforge.data.sampling.lstm import preprocess_lstm

        x = [np.array([[[1.], [3.], [5.]]], dtype=np.float32)]
        labels = [np.array([1.], dtype=np.float32)]
        _, _, loader, _ = preprocess_lstm(x, labels, x, labels, x, labels,
                                          exponential_smoothing=True)
        actual, _ = next(iter(loader))
        decay = 1. - 2. / 41.
        expected = np.array([1., (decay + 3.) / (decay + 1.),
                             (decay ** 2 + 3. * decay + 5.) / (decay ** 2 + decay + 1.)])
        np.testing.assert_allclose(actual.reshape(-1).numpy(), expected, rtol=1e-7)


class FD001ReaderTest(unittest.TestCase):
    def test_fit_uses_training_engines_and_preserves_terminal_targets(self):
        from benchmarks.datasets.loading import load_data
        from benchmarks.datasets.readers.cmapss import CmapssReader

        root = Path(CmapssReader(fd=1)._CMAPSS_ROOT)
        if not (root / "train_FD001.txt").is_file():
            self.skipTest("Local FD001 files unavailable")

        received = []
        fit = CmapssReader._fit_scaler

        def capture(reader, features, conditions):
            received.extend(features)
            return fit(reader, features, conditions)

        with patch.object(CmapssReader, "_fit_scaler", capture):
            train, y_train, valid, y_valid, test, y_test, _ = load_data("FD001", 0)
        self.assertEqual(len(received), 70)
        raw = np.loadtxt(str(root / "train_FD001.txt"))
        expected = raw[raw[:, 0] == 31][:, np.array(CmapssReader(fd=1).feature_select) + 2]
        np.testing.assert_array_equal(received[0], expected)
        self.assertEqual((len(train), len(valid), len(test)), (70, 30, 100))
        self.assertEqual(test[0].shape, (1, 30, 14))
        np.testing.assert_array_equal(np.concatenate(y_test), np.loadtxt(str(root / "RUL_FD001.txt")))


if __name__ == "__main__":
    unittest.main()

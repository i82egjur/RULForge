"""Optional one-epoch smoke runs on local, read-only datasets."""
import os
import unittest

import numpy as np
import torch

from tools._benchmark import experiment
from rulforge.data import SensorPartitions
from benchmarks.datasets.loading import load_partitions


@unittest.skipUnless(os.environ.get("RUL_DATASET_SMOKE") == "1", "requires local FD001 and FEMTO1")
class UnifiedIntegrationTest(unittest.TestCase):
    def _run(self, name, score, count):
        torch.set_num_threads(1)
        data = load_partitions(name)
        x_train, y_train = data.train
        x_val, y_val = data.validation
        if name == "FEMTO1":
            self.assertFalse(data.shared_validation_runs)
            self.assertEqual(len(x_train), 1)
            self.assertEqual(len(x_val), 1)
            self.assertEqual(len(x_train[0]), 2803)
            self.assertEqual(len(x_val[0]), 871)
        small = SensorPartitions(
            ([run[-8:] for run in x_train[:2]], [run[-8:] for run in y_train[:2]]),
            ([run[-4:] for run in x_val[:2]], [run[-4:] for run in y_val[:2]]),
            data.test, data.dataset, validation_labels_known=data.validation_labels_known)
        run = experiment("lstm", name, partitions=small, overrides={"epochs": 1}, device="cpu")
        run.fit()
        report = run.evaluate(metrics=["rmse", score, "kruskal_stress", "crps"])
        self.assertEqual(report["sample_count"], count)
        self.assertEqual(report["random_seed"], 0)
        self.assertEqual(report["config"]["epochs"], 1)
        self.assertEqual(report["metrics"]["deterministic"][score]["status"], "ok")
        self.assertTrue(np.isfinite(report["metrics"]["deterministic"]["rmse"]["value"]))
        self.assertEqual(report["metrics"]["representation"]["kruskal_stress"]["status"], "ok")
        self.assertEqual(report["metrics"]["probabilistic"]["crps"]["status"], "missing_input")
        self.assertIsNone(report["metrics"]["probabilistic"]["crps"]["value"])
        return report

    def test_fd001(self):
        self._run("FD001", "nasa_score", 100)

    def test_femto1(self):
        report = self._run("FEMTO1", "phm2012_score", 5)
        self.assertEqual(report["config"]["feature_extractor"]["patch_size"], 64)

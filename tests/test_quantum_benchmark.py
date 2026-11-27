"""Independent checks of five-seed summary and paired asset handling."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_quantum_benchmark import bootstrap
from run_quantum_benchmark import summarize, write_csv


class BenchmarkResultsTest(unittest.TestCase):
    def test_partial_group_excludes_failures_and_uses_sample_std(self):
        group = dict(suite="primary", dataset="FD001", model="bayesrul_hnn",
                     config_id="linear", device="cpu", backend="pytorch")
        rows = [dict(group, seed=seed, status=status, rmse=rmse) for seed, status, rmse in
                ((1, "succeeded", 4), (2, "succeeded", 8), (3, "failed", 900),
                 (4, "running", 100), (5, "queued", 100))]
        means, stds = summarize(rows)
        self.assertFalse(means[0]["complete"])
        self.assertEqual(means[0]["n_expected_seeds"], 5)
        self.assertEqual(means[0]["n_completed_seeds"], 2)
        self.assertEqual(means[0]["rmse"], 6)
        self.assertAlmostEqual(stds[0]["rmse"], math.sqrt(8))
        self.assertTrue(math.isnan(stds[0]["crps"]))
        self.assertTrue(math.isnan(summarize(rows[:1])[1][0]["rmse"]))

    def test_bootstrap_shared_assets_preserves_constant_paired_effect(self):
        with TemporaryDirectory() as directory:
            left = Path(directory) / "left.csv"
            right = Path(directory) / "right.csv"
            fields = ("asset", "index", "target", "prediction", "crps")
            base = [dict(asset=i, index=0, target=2, prediction=2, crps=1) for i in (4, 5)]
            write_csv(right, base, fields)
            write_csv(left, [dict(row, prediction=5, crps=3) for row in base], fields)
            a = {i: {"prediction_path": left} for i in range(1, 6)}
            b = {i: {"prediction_path": right} for i in range(1, 6)}
            result = bootstrap(a, b, repetitions=50)
            self.assertEqual(result["n_assets"], 2)
            for field in ("rmse_delta", "rmse_low", "rmse_high"):
                self.assertEqual(result[field], 3)
            for field in ("crps_delta", "crps_low", "crps_high"):
                self.assertEqual(result[field], 2)


if __name__ == "__main__":
    unittest.main()

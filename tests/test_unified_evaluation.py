import itertools
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.manifold import trustworthiness
import torch

from benchmarks.datasets.configuration import load_config
from rulforge.evaluation import Evaluator
from rulforge.evaluation.evaluator import REGISTRY
from rulforge.configs import PRESET_NAMES as ACTIVE_MODELS


class ConfigTest(unittest.TestCase):
    def test_all_active_models_have_defaults(self):
        for name in ACTIVE_MODELS:
            with self.subTest(name=name):
                config = load_config(name)
                self.assertGreater(config["batch_size"], 0)
                self.assertEqual(config["feature_extractor"]["patch_size"], 64)
        self.assertEqual(load_config("rbm")["lr"], 1e-4)
        self.assertEqual(load_config("contrastive-loss")["tau"], 0.15206535225254367)
        self.assertEqual(load_config("vae")["dropout"], 0.1)
        self.assertEqual(load_config("bayesian_lstm")["epochs"], 100)
        self.assertEqual(load_config("rvae")["early_stopping"], 25)
        self.assertEqual(load_config("temporal_loss")["batch_size"], 64)
        self.assertEqual(load_config("gan")["batch_size"], 128)

    def test_contrastive_preset_uses_the_shared_sigmoid_readout(self):
        config = load_config("contrastive-enhanced")
        self.assertEqual(config["architectures"]["model"], "recurrent_rul")
        self.assertEqual(config["architectures"]["regressor"]["hyperparameters"]["output_activation"], "sigmoid")

    def test_precedence_and_nested_merge(self):
        self.assertEqual(load_config("lstm")["batch_size"], 32)
        self.assertEqual(load_config("contrastive-enhanced")["batch_size"], 128)
        self.assertEqual(load_config("FC_STGNN")["graph_batch_size"], 160)
        self.assertEqual(load_config("FC_STGNN", "FD001")["graph_batch_size"], 100)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "overrides.json"
            path.write_text('{"graph_batch_size": 4, "architecture": {"hidden_dim": 6}}')
            result = load_config("FC_STGNN", "FD001", path)
        self.assertEqual(result["graph_batch_size"], 4)
        self.assertEqual(result["architecture"]["hidden_dim"], 6)
        self.assertEqual(result["architecture"]["num_node"], 15)

    def test_reject_unknown_and_wrong_types(self):
        for bad in ({"architecture": {"nope": 2}}, {"epochs": False}, {"lr": "0.01"},
                    {"feature_extractor": {"band": [20]}}, {"lr": float("nan")}):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                load_config("lstm", overrides=bad)

    def test_graph_training_uses_the_common_override_names(self):
        config = load_config("FC_STGNN", "cmapss-fd001", {"epochs": 2, "batch_size": 8})
        self.assertEqual(config["graph_training"]["num_epochs"], 2)
        self.assertEqual(config["graph_batch_size"], 8)
        with self.assertRaisesRegex(ValueError, "training.sampling is fixed"):
            load_config("lstm", overrides={"training": {"sampling": "graph"}})
        with self.assertRaisesRegex(ValueError, "architectures.model requires"):
            load_config("lstm", overrides={"architectures": {"model": "seq2seq"}})


class EvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.evaluate = Evaluator().evaluate

    def test_deterministic_and_protocols_match_original(self):
        y, p = np.array([20., 20.]), np.array([7., 30.])
        metrics = self.evaluate(y, p, dataset={"name": "FD001", "protocol": "nasa"})["metrics"]
        self.assertEqual(set().union(*map(set, metrics.values())), set(Evaluator.available_metrics()))
        d = metrics["deterministic"]
        for name, val in (("rmse", math.sqrt(134.5)), ("mse", 134.5), ("mae", 11.5),
                          ("nasa_score", 2 * math.expm1(1.))):
            self.assertAlmostEqual(d[name]["value"], val)
        self.assertEqual(d["phm2012_score"]["status"], "not_applicable")
        self.assertEqual(metrics["representation"]["kruskal_stress"]["status"], "missing_input")
        self.assertEqual(metrics["probabilistic"]["crps"]["status"], "missing_input")
        femto = self.evaluate(y, p, dataset={"name": "FEMTO1", "protocol": "phm2012"}, metrics=["phm2012_score", "nasa_score"])
        scores = femto["metrics"]["deterministic"]
        expected = (2 ** (-65 / 20.) + 2 ** (-50 / 5.)) / 2
        self.assertAlmostEqual(scores["phm2012_score"]["value"], expected)
        self.assertEqual(scores["nasa_score"]["status"], "not_applicable")
        val = self.evaluate(y, p, dataset="FD001", partition="validation", metrics=["nasa_score"])
        self.assertEqual(val["metrics"]["deterministic"]["nasa_score"]["status"], "not_applicable")

    def test_gaussian_mean_confidence_and_metrics(self):
        case = {"kind": "gaussian", "mean": [1., 3.], "std": [2., 2.]}
        report = self.evaluate([1., 3.], [0., 0.], distribution=case)
        self.assertEqual(report["metrics"]["deterministic"]["rmse"]["value"], 0.)
        prob = report["metrics"]["probabilistic"]
        self.assertAlmostEqual(prob["crps"]["value"], 2. * (math.sqrt(2.) - 1) / math.sqrt(math.pi))
        self.assertAlmostEqual(prob["mpiw"]["value"], 4 * 1.6448536269514722)
        self.assertAlmostEqual(prob["nmpiw"]["value"], prob["mpiw"]["value"] / 2)
        self.assertAlmostEqual(prob["nll"]["value"], math.log(2 * math.sqrt(2 * math.pi)))
        self.assertEqual(prob["picp"]["value"], 1.)
        self.assertAlmostEqual(prob["reliability_score"]["value"], 0.1)
        mixture = {"kind": "gaussian_mixture", "loc": [[1, 3]], "scale": [[2, 2]]}
        other = self.evaluate([1., 3.], distribution=mixture)["metrics"]["probabilistic"]
        for name in prob:
            self.assertEqual(other[name]["status"], prob[name]["status"])
            if math.isnan(prob[name]["value"]):
                self.assertTrue(math.isnan(other[name]["value"]))
            else:
                self.assertAlmostEqual(other[name]["value"], prob[name]["value"], places=9)

    def test_empirical_crps_matches_pairwise_original(self):
        samples = np.array([[1., 2.], [4., 2.], [5., 2.]])
        target = np.array([3., 1.])
        r = self.evaluate(target, distribution={"kind": "samples", "samples": samples},
                          metrics=["crps", "rmse", "nll", "min_predictive_std"])["metrics"]
        want = np.abs(samples - target).mean() - 0.5 * np.abs(samples[:, None] - samples).mean()
        self.assertAlmostEqual(r["probabilistic"]["crps"]["value"], want)
        self.assertEqual(r["probabilistic"]["nll"]["status"], "not_applicable")
        self.assertEqual(r["probabilistic"]["min_predictive_std"]["value"], 0.)
        self.assertEqual(set(r["deterministic"]), {"rmse"})
        self.assertEqual(r["representation"], {})

    def test_quantiles_intervals_and_missing_mean(self):
        quantiles = dict(kind="quantiles", levels=[0., .5, 1.], quantiles=[[0.], [1.], [2.]])
        r = self.evaluate([1.], distribution=quantiles)["metrics"]
        self.assertEqual(r["deterministic"]["rmse"]["value"], 0.)
        self.assertAlmostEqual(r["probabilistic"]["mpiw"]["value"], 1.8)
        self.assertEqual(r["probabilistic"]["nmpiw"]["status"], "not_applicable")
        partial = dict(quantiles, levels=[.05, .5, .95])
        p = self.evaluate([1.], distribution=partial)["metrics"]["probabilistic"]
        self.assertEqual(p["picp"]["status"], "ok")
        self.assertEqual(p["crps"]["status"], "not_applicable")
        interval = dict(kind="interval", lower=[1.], upper=[2.], confidence=.8)
        r = self.evaluate([1.], distribution=interval, evaluation_parameters={"confidence": .8})["metrics"]
        self.assertEqual(r["deterministic"]["rmse"]["status"], "missing_input")
        self.assertEqual(r["probabilistic"]["picp"]["value"], 1.)
        self.assertEqual(r["probabilistic"]["crps"]["status"], "not_applicable")
        r = self.evaluate([1.], distribution=interval)["metrics"]["probabilistic"]
        self.assertEqual(r["picp"]["status"], "not_applicable")

    def test_representation_parity_and_concordance(self):
        y = np.array([1., 3., 6., 8.5, 11., 12.])
        z = np.array([[0., 1.], [1., 0.], [2., 5.], [3., 4.], [5., 0.], [5., 0.]])
        td, zd = pdist(y[:, None]), pdist(z)
        pairs = [(i, j) for i, j in itertools.combinations(range(len(td)), 2) if td[i] != td[j]]
        expected = np.mean([.5 if zd[i] == zd[j] else (td[i] - td[j]) * (zd[i] - zd[j]) > 0
                            for i, j in pairs])
        results = self.evaluate(y, representations=z, evaluation_parameters={"n_neighbors": 2})["metrics"]["representation"]
        self.assertAlmostEqual(results["concordance_index"]["value"], expected)
        fitted = td * td.dot(zd) / td.dot(td)
        self.assertAlmostEqual(results["kruskal_stress"]["value"],
                               np.sqrt(((fitted - zd)**2).sum() / ((zd**2).sum() + 1e-12)))
        self.assertAlmostEqual(results["trustworthiness"]["value"], trustworthiness(y[:, None], z, n_neighbors=2))
        scale = zd.dot(td) / (zd.dot(zd) + 1e-12)
        self.assertAlmostEqual(results["temporal_reference_stress"]["value"],
                               np.sqrt(((scale * zd - td)**2).sum() / ((td**2).sum() + 1e-12)))

    def test_trajectory_modes_censoring_and_ties(self):
        y = [0., 1., 5., 6., 10.]
        z = [[0.], [2.], [5.], [7.], [50.]]
        args = dict(trajectory_ids=[1, 1, 2, 2, 2], censored=[False, False, False, False, True],
                    timestamps=y, metrics=["concordance_index", "kruskal_stress"], representations=z)
        r = self.evaluate(y, evaluation_parameters={"pair_mode": "intra"}, **args)["metrics"]["representation"]
        self.assertEqual(r["concordance_index"]["status"], "not_applicable")
        self.assertAlmostEqual(r["kruskal_stress"]["value"], 0.)
        r = self.evaluate(y, evaluation_parameters={"pair_mode": "inter"}, **args)["metrics"]["representation"]
        self.assertEqual(r["concordance_index"]["value"], 1.)
        args.pop("trajectory_ids")
        r = self.evaluate(y, evaluation_parameters={"pair_mode": "intra"}, **args)["metrics"]["representation"]
        self.assertEqual(r["kruskal_stress"]["status"], "missing_input")

    def test_strict_serialization_and_overflow(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.json"
            kwargs = dict(metrics=["rmse", "nasa_score", "log_nasa_score", "crps"], dataset={"name": "FD001", "protocol": "nasa"},
                          random_seed=np.int64(7), config={"tensor": torch.tensor([1., 2.])},
                          output_path=path)
            report = self.evaluate([0.], [10000.], **kwargs)
            self.assertTrue(math.isnan(report["metrics"]["probabilistic"]["crps"]["value"]))
            strict = json.loads(path.read_text(), parse_constant=lambda value: self.fail(value))
            self.assertEqual(strict["random_seed"], 7)
            self.assertEqual(strict["config"]["tensor"], [1., 2.])
            self.assertIsNone(strict["metrics"]["deterministic"]["nasa_score"]["value"])
            self.assertEqual(strict["metrics"]["deterministic"]["nasa_score"]["status"], "error")
            self.assertAlmostEqual(strict["metrics"]["deterministic"]["log_nasa_score"]["value"], 1000.)
            with self.assertRaises(FileExistsError):
                self.evaluate([0.], [10000.], **kwargs)

    def test_unexpected_metric_errors_propagate(self):
        def broken(residual):
            raise RuntimeError("implementation failure")

        with patch.dict(REGISTRY, rmse=REGISTRY["rmse"]._replace(function=broken)):
            with self.assertRaisesRegex(RuntimeError, "implementation failure"):
                self.evaluate([1.], [1.], metrics=["rmse"])

    def test_invalid_inputs_raise(self):
        for args in ({"metrics": ["unknown"]}, {"metrics": "rmse"},
                     {"y_pred": [[1., 2.]]}, {"representations": [[1.], [2.]]},
                     {"distribution": dict(kind="gaussian", mean=[1.], std=[0.])},
                     {"distribution": dict(kind="quantiles", levels=[0., 1.], quantiles=[[2.], [1.]])},
                     {"evaluation_parameters": {"confidence": 1}}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.evaluate([1.], **args)

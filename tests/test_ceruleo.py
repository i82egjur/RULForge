"""Regression tests for the native CeRULEo catalog and its evaluator contract."""
import math
import unittest

import numpy as np
import torch
from torch import nn

from rulforge.methods import DirectRegression
from rulforge.methods.direct_regression.deterministic.direct_regression import _ARCHITECTURES
from tools._benchmark import available_methods, experiment
from benchmarks.datasets.configuration import load_config
from rulforge.components.generic.layers.batch_norm import CatalogBatchNorm
from rulforge.components.generic.layers.lstm import CatalogLSTM
from rulforge.components.direct_regression.architectures.convolutional import InceptionTime, MVCNN
from rulforge.components.direct_regression.architectures.recurrent import CNLSTM
from rulforge.data.partitions import SensorPartitions
from rulforge.evaluation import evaluate_predictions
from types import SimpleNamespace


# Independent trainable counts for (30, 14) and (40, 22) from the Keras reference.
COUNTS = {
    "CNLSTM": (215675, 293499),
    "InceptionTime": (498433, 499969),
    "MVCNN": (729971, 2024261),
}

# Intermediate shapes omit the batch dimension.
SHAPES = {
    "CNLSTM": {"4": (64, 15), "7": (128, 7), "10": (256, 3),
               "13": (10, 15), "14": (10, 32), "15": (32,)},
    "InceptionTime": {"2.main.0.branches.1": (32, 30), "2": (128, 30),
                      "3": (128, 30), "4": (128,)},
    "MVCNN": {"1.stem": (30, 30, 14), "1.branches.2": (30, 30, 14),
              "1.collapse": (30, 91, 1), "1": (91, 1, 30), "2": (2730,)},
}


class TestCeRULEo(unittest.TestCase):
    def test_canonical_assemblies_and_public_classes(self):
        specialized = dict(CNLSTM=CNLSTM, InceptionTime=InceptionTime, MVCNN=MVCNN)
        for name in COUNTS:
            with self.subTest(model=name):
                self.assertIsInstance(DirectRegression(architecture=name, device="cpu"), DirectRegression)
                self.assertIs(_ARCHITECTURES[name], specialized[name])

    def test_catalog_defaults_initializers_and_dimensions(self):
        torch.manual_seed(0)
        for name, counts in COUNTS.items():
            self.assertIn(name, available_methods())
            for dataset, shape, count in zip(("FD001", "FEMTO1"), ((30, 14), (40, 22)), counts):
                with self.subTest(model=name, dataset=dataset):
                    config = load_config(name, dataset)
                    self.assertEqual(config["architectures"]["model"], name)
                    public_model = DirectRegression(architecture=name, device="cpu")
                    loaders = SimpleNamespace(train=[(torch.randn(3, *shape), torch.ones(3))])
                    model, _ = public_model._initialize_network(config, loaders, torch.device("cpu"), None)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                    self.check_initializers(model)
                    if dataset == "FD001":
                        self.check_dimensions(model, name, shape)

    def check_initializers(self, model):
        recurrent = set()
        forget_bias = set()
        for layer in model.modules():
            if isinstance(layer, CatalogLSTM):
                recurrent.add(layer.recurrent_projection)
                forget_bias.add(layer.input_projection)
                width = layer.hidden_size
                matrix = layer.recurrent_projection.weight
                np.testing.assert_allclose(matrix.t().mm(matrix).detach().numpy(),
                                           np.eye(width), atol=1e-6)
                expected = np.zeros(4 * width)
                expected[width:2 * width] = 1.
                np.testing.assert_array_equal(layer.input_projection.bias.detach().numpy(), expected)
        for layer in model.modules():
            if isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d)) and layer not in recurrent:
                weight = layer.weight.detach()
                receptive_field = np.prod(weight.shape[2:])
                bound = math.sqrt(6. / ((weight.size(0) + weight.size(1)) * receptive_field))
                self.assertLessEqual(weight.abs().max().item(), bound + 1e-7)
                self.assertGreater(weight.abs().max().item(), 0.)
                if layer.bias is not None and layer not in forget_bias:
                    self.assertTrue(torch.equal(layer.bias, torch.zeros_like(layer.bias)))
            if isinstance(layer, CatalogBatchNorm):
                self.assertTrue(torch.equal(layer.weight, torch.ones_like(layer.weight)))
                self.assertTrue(torch.equal(layer.bias, torch.zeros_like(layer.bias)))
                self.assertTrue(torch.equal(layer.running_mean, torch.zeros_like(layer.running_mean)))
                self.assertTrue(torch.equal(layer.running_var, torch.ones_like(layer.running_var)))

    def check_dimensions(self, model, name, shape):
        captured = {}
        expected = SHAPES[name]
        for path, layer in model.encoder.named_modules():
            if path in expected:
                layer.register_forward_hook(
                    lambda _, inputs, output, path=path: captured.update({path: tuple(output.shape[1:])}))
        sample = torch.randn(3, *shape, requires_grad=True)
        output, embedding = model.eval().predict_with_representation(sample)
        self.assertEqual(captured, expected)
        self.assertEqual(tuple(output.shape), (3, 1))
        self.assertEqual(embedding.size(0), 3)
        output.sum().backward()
        self.assertTrue(torch.isfinite(sample.grad).all().item())
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters()))

    def test_configured_components(self):
        rng = np.random.RandomState(4)
        raw = rng.randn(3, 30, 14).astype("float32")
        split = ([raw], [np.array([2., 1., 0.], dtype="float32")])
        partitions = SensorPartitions(split, split, split, dataset="FD001")
        overrides = {"architectures": {
            "encoder": {"hyperparameters": {"nb_filters": 4}},
            "regressor": {"name": "mlp", "hyperparameters": {"hidden_dims": [5]}}}}
        run = experiment("InceptionTime", "FD001", partitions=partitions, device="cpu", overrides=overrides)
        self.assertEqual(run.model.encoder.output_size, 16)
        self.assertEqual(run.model.regressor[0].out_features, 5)
        self.assertEqual(run.predict()["representations"].shape, (3, 16))

        config = load_config("MVCNN", overrides={"architecture": {"dropout": 0.2}})
        self.assertEqual(config["architecture"], {"dropout": 0.2})
        model = MVCNN((30, 14), **config["architecture"])
        self.assertEqual(model.encoder[5].p, 0.2)

    def test_architecture_geometry_and_singleton_normalization(self):
        with self.assertRaisesRegex(ValueError, "at least 8"):
            CNLSTM((7, 2), **load_config("CNLSTM")["architecture"])
        with self.assertRaisesRegex(ValueError, "remain positive"):
            InceptionTime((30, 2), kernel_size=2, inception_number=3)
        bn = CatalogBatchNorm(2)
        self.assertTrue(torch.equal(bn(torch.tensor([[2., 4.]])), torch.zeros(1, 2)))
        np.testing.assert_allclose(bn.running_mean.numpy(), [0.02, 0.04], atol=1e-6)
        np.testing.assert_allclose(bn.running_var.numpy(), [.99, .99], atol=1e-6)

    def test_auxiliary_event_evaluation(self):
        labels = torch.tensor([0.1, 0.2, 0.3])
        failure_targets = torch.tensor([1., 0., 0.])
        prediction = torch.tensor([[0.2, .6], [.1, .1], [.4, .9]])
        report = evaluate_predictions(labels, prediction[:, 0], metrics=["rmse", "crps"],
                                      auxiliary={"failure": {"y_true": failure_targets,
                                                             "y_pred": prediction[:, 1]}})
        failure = report["auxiliary"]["failure"]
        self.assertAlmostEqual(failure["metrics"]["accuracy"]["value"], 2. / 3.)
        self.assertAlmostEqual(failure["metrics"]["brier_score"]["value"], (.16 + .01 + .81) / 3.)
        self.assertIsNone(report["metrics"]["probabilistic"]["crps"]["value"])

if __name__ == "__main__":
    unittest.main()

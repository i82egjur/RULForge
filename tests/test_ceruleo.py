"""Regression tests for the native CeRULEo catalog and its evaluator contract."""
import math
import unittest

import numpy as np
import torch
from torch import nn

from rulforge import available_methods, experiment, load_config, models
from rulforge.architectures.components.keras_compat import CatalogBatchNorm, CatalogLSTM
from rulforge.data.partitions import SensorPartitions
from rulforge.evaluation import evaluate_predictions
from rulforge.losses import stage_loss
from rulforge.trainers._state import binary_event_targets


# Independent trainable counts for (30, 14) and (40, 22) from the Keras reference.
COUNTS = {
    "CNLSTM": (215675, 293499),
    "InceptionTime": (498433, 499969),
    "MSWRLRCN": (41277, 57037),
    "MVCNN": (729971, 2024261),
    "MultiScaleConvolutional": (27713, 57153),
    "MultiTaskRUL": (5792, 6272),
    "XCM": (47875, 63491),
    "XiangQiangJianQiao": (44362, 90362),
}

# Intermediate shapes omit the batch dimension.
SHAPES = {
    "CNLSTM": {"4": (64, 15), "7": (128, 7), "10": (256, 3),
               "13": (10, 15), "14": (10, 32), "15": (32,)},
    "InceptionTime": {"2.main.0.branches.1": (32, 30), "2": (128, 30),
                      "3": (128, 30), "4": (128,)},
    "MSWRLRCN": {"first.3": (14, 15), "second.1": (14, 7),
                 "first_recurrence": (40,), "fused_recurrence.0": (54, 40),
                 "fused_recurrence.2": (54, 40), "fused_recurrence.4": (40,)},
    "MVCNN": {"1.stem": (30, 30, 14), "1.branches.2": (30, 30, 14),
              "1.collapse": (30, 91, 1), "1": (91, 1, 30), "2": (2730,)},
    "MultiScaleConvolutional": {"2.branches.0": (5, 30, 14), "2": (5, 30, 14),
                                "3": (10, 30, 14), "5": (1, 30, 14), "7": (420,)},
    "MultiTaskRUL": {"1": (30, 15), "2": (30, 15), "3": (15,)},
    "XCM": {"spatial": (128, 30, 14), "temporal": (128, 30),
            "compress_spatial": (1, 30, 14), "compress_temporal": (1, 30),
            "fuse.0": (128, 30)},
    "XiangQiangJianQiao": {"2": (10, 30, 14), "8": (1, 30, 14), "10": (420,)},
}


class TestCeRULEo(unittest.TestCase):
    def test_catalog_defaults_initializers_and_dimensions(self):
        torch.manual_seed(0)
        for name, counts in COUNTS.items():
            self.assertIn(name, available_methods())
            for dataset, shape, count in zip(("FD001", "FEMTO1"), ((30, 14), (40, 22)), counts):
                with self.subTest(model=name, dataset=dataset):
                    config = load_config(name, dataset)
                    self.assertEqual(config["architectures"]["model"], name)
                    model = getattr(models, name)(shape)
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
        self.assertEqual(tuple(output.shape), (3, 2 if name == "MultiTaskRUL" else 1))
        self.assertEqual(embedding.size(0), 3)
        output.sum().backward()
        self.assertTrue(torch.isfinite(sample.grad).all().item())
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters()))

    def test_configured_components_and_legacy_mvc_config(self):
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

        config = load_config("MVCNN", overrides={"architecture": {"window": 64, "dropout": 0.2}})
        self.assertEqual(config["architecture"], {"dropout": 0.2})
        model = models.MVCNN((30, 14), window=64, **config["architecture"])
        self.assertEqual(model.encoder[5].p, 0.2)

    def test_architecture_geometry_and_singleton_normalization(self):
        with self.assertRaisesRegex(ValueError, "at least 8"):
            models.CNLSTM((7, 2), **load_config("CNLSTM")["architecture"])
        with self.assertRaisesRegex(ValueError, "at least four"):
            models.MSWRLRCN((3, 2))
        with self.assertRaisesRegex(ValueError, "remain positive"):
            models.InceptionTime((30, 2), kernel_size=2, inception_number=3)
        with self.assertRaisesRegex(ValueError, "Expected"):
            models.XCM((30, 14))(torch.randn(1, 29, 14))
        bn = CatalogBatchNorm(2)
        self.assertTrue(torch.equal(bn(torch.tensor([[2., 4.]])), torch.zeros(1, 2)))
        np.testing.assert_allclose(bn.running_mean.numpy(), [0.02, 0.04], atol=1e-6)
        np.testing.assert_allclose(bn.running_var.numpy(), [.99, .99], atol=1e-6)

    def test_multitask_loss_and_evaluation_are_separate(self):
        labels = torch.tensor([0.1, 0.2, 0.3])
        targets = binary_event_targets(labels, {"failure": .2})
        np.testing.assert_array_equal(targets[:, 1].numpy(), [1., 0., 0.])
        prediction = torch.tensor([[0.2, .6], [.1, .1], [.4, .9]], requires_grad=True)
        criterion = stage_loss(load_config("MultiTaskRUL"), "supervised")
        loss = criterion(prediction, targets)
        expected = .01 - (2 * math.log(.6) + math.log(.9) + math.log(.1)) / 3
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all().item())
        report = evaluate_predictions(labels, prediction[:, 0], metrics=["rmse", "crps"],
                                      auxiliary={"failure": {"y_true": targets[:, 1],
                                                             "y_pred": prediction[:, 1]}})
        failure = report["auxiliary"]["failure"]
        self.assertAlmostEqual(failure["metrics"]["accuracy"]["value"], 2. / 3.)
        self.assertAlmostEqual(failure["metrics"]["brier_score"]["value"], (.16 + .01 + .81) / 3.)
        self.assertIsNone(report["metrics"]["probabilistic"]["crps"]["value"])

    def test_xcm_feature_extraction_runs_once_for_prediction_and_explanation(self):
        rng = np.random.RandomState(3)
        raw = rng.randn(3, 512, 2).astype("float32")
        split = ([raw], [np.array([2., 1., 0.], dtype="float32")])
        test = ([raw], [np.array([0.], dtype="float32")])
        data = SensorPartitions(split, split, test, dataset="FEMTO1")
        run = experiment("XCM", "FEMTO1", partitions=data, device="cpu",
                         overrides={"architecture": {"n_filters": 4}})
        calls = []
        run.model.feature_extractor.register_forward_hook(lambda *args: calls.append(1))
        self.assertEqual(run.predict()["y_pred"].shape, (1,))
        self.assertEqual(len(calls), 1)
        run.model.train()
        maps = run.model.explain(torch.from_numpy(raw[0]))
        self.assertTrue(run.model.training)
        self.assertEqual(len(calls), 2)
        self.assertEqual([tuple(value.shape) for value in maps], [(8, 22), (8,)])
        self.assertTrue(all(torch.isfinite(value).all().item() for value in maps))


if __name__ == "__main__":
    unittest.main()

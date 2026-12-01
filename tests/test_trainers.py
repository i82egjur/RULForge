"""Exercise the direct component API and fitted checkpoint contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from rulforge.data import FeatureExtractor, SensorPartitions, TrajectoryMetadata
from tools._benchmark import experiment, load_model
from rulforge.methods._experiment import BaseTrainer
from rulforge.methods.direct_regression.deterministic.direct_regression import DirectRegression
from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.representation_learning.fine_tuning import Frozen
from rulforge.components.generic.training.standard import Standard
from rulforge.data.sampling import LoaderPartitions


class TrainerComponentTest(unittest.TestCase):
    def test_frozen_encoder_readout_and_checkpoint(self):
        torch.manual_seed(5)
        inputs = torch.randn(6, 3)
        targets = torch.linspace(0., 1., 6)
        batches = [(inputs, targets)]
        partitions = LoaderPartitions(batches, batches, batches, 1.)
        encoder, regressor = nn.Linear(3, 2), nn.Linear(2, 1)
        trainer = BaseTrainer(
            stages=DirectRegression._stages, model=EncodedRegressor(encoder, regressor),
            regression_loss=nn.MSELoss(), validation_loss=nn.MSELoss(),
            fine_tuning_strategy=Frozen(encoder, regressor),
            optimization_strategy=Standard(lambda parameters: torch.optim.SGD(parameters, lr=.05)),
            hyperparameters={"epochs": 2, "early_stopping": 1,
                             "training": {"sampling": "lstm", "objective": "point"}}, data=partitions,
            random_seed=3, device="cpu")
        self.assertIsInstance(trainer, BaseTrainer)
        encoder_before, head_before = encoder.weight.detach().clone(), regressor.weight.detach().clone()
        trainer.fit()
        self.assertTrue(torch.equal(encoder_before, encoder.weight))
        self.assertFalse(torch.equal(head_before, regressor.weight))
        self.assertEqual(trainer.encode().shape, (6, 2))
        with TemporaryDirectory() as path:
            checkpoint = Path(path) / "model.pt"
            trainer.save_checkpoint(checkpoint)
            expected = regressor.weight.detach().clone()
            with torch.no_grad():
                regressor.weight.zero_()
            encoder.weight.requires_grad_(True)
            trainer.load_checkpoint(checkpoint)
            self.assertTrue(torch.equal(expected, regressor.weight))
            self.assertFalse(encoder.weight.requires_grad)
            output = Path(path) / "evaluation.json"
            result = trainer.evaluate(metrics=["rmse", "crps"], output_path=output)
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertIsNone(result["metrics"]["probabilistic"]["crps"]["value"])
            self.assertTrue(result["metrics"]["probabilistic"]["crps"]["reason"])


    def test_public_checkpoint_with_custom_components(self):
        class MeanEncoder(nn.Module):
            output_size = 3
            output_kind = "vector"

            def forward(self, x):
                return x.mean(dim=1)

        class CustomTrainer(BaseTrainer):
            pass

        rng = np.random.RandomState(1)
        x = [rng.normal(size=(6, 4, 3)).astype(np.float32)]
        y = [np.arange(5, -1, -1, dtype=np.float32)]
        split = (x, y)
        partitions = SensorPartitions(split, split, split)
        components = dict(encoder=MeanEncoder(), regressor=nn.Linear(3, 1), loss=nn.L1Loss(),
                          trainer_class=CustomTrainer)
        run = experiment(partitions=partitions, device="cpu", overrides={"epochs": 1}, **components)
        self.assertIsInstance(run, CustomTrainer)
        run.fit()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            run.save_checkpoint(path)
            with self.assertRaisesRegex(ValueError, "original custom components"):
                load_model(path, partitions=partitions)
            prediction = run.predict()["y_pred"]
            components["regressor"] = nn.Linear(3, 1)
            restored = load_model(path, device="cpu", partitions=partitions, **components)
            np.testing.assert_array_equal(prediction, restored.predict()["y_pred"])
            self.assertEqual(run.history, restored.history)

    def test_feature_extractor_and_metadata_at_public_boundary(self):
        rng = np.random.RandomState(2)
        x = [rng.normal(size=(6, 4, 3)).astype(np.float32)]
        y = [np.arange(5, -1, -1, dtype=np.float32)]
        split = (x, y)
        metadata = TrajectoryMetadata(ids=("run_01",), timestamps=(np.arange(12, 18),),
                                      censored=(np.array([0, 0, 0, 0, 1, 1], dtype=bool),))
        partitions = SensorPartitions(split, split, split, test_metadata=metadata)
        extractor = FeatureExtractor(features=["mean"], patch_size=2)
        calls = []
        extractor.register_forward_hook(lambda *args: calls.append(None))
        run = experiment(partitions=partitions, device="cpu", feature_extractor=extractor)
        self.assertEqual(calls, [])
        prediction = run.predict()
        self.assertEqual(len(calls), 1)
        resolved = partitions.evaluation_metadata(prediction["y_true"])
        np.testing.assert_array_equal(resolved["trajectory_ids"], ["run_01"] * 6)
        np.testing.assert_array_equal(resolved["timestamps"], np.arange(12, 18))
        terminal = partitions.evaluation_metadata(prediction["y_true"][-1:])
        self.assertEqual(terminal["timestamps"].tolist(), [17])
        self.assertEqual(terminal["censored"].tolist(), [True])

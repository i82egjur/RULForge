"""Characterize scientific and extension contracts exercised by code reduction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from tools._benchmark import experiment, load_model
from rulforge.components.generic.decoders.convolutional import Decoder
from rulforge.components.generic.encoders.convolutional import Encoder
from rulforge.data import SensorPartitions
from benchmarks.datasets.readers.cnc_milling import CNCMillingReader
from benchmarks.datasets.readers.milling import MillingReader
from rulforge.methods._experiment import BaseTrainer
from rulforge.data.sampling.loader_partitions import LoaderPartitions
from rulforge.methods.direct_regression.validation import point_validation_score
from rulforge.core.training.validation import batch_mean


class ScientificContractTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.RandomState(53)
        windows = [rng.normal(size=(length, 50, 14)).astype(np.float32) for length in (5, 4)]
        self.complete = (windows[:1], [np.arange(4, -1, -1, dtype=np.float32)])
        self.censored = (windows[1:], [np.arange(7, 3, -1, dtype=np.float32)])
        self.mixed = tuple(full + partial for full, partial in zip(self.complete, self.censored))

    def test_rgcnu_point_objective_updates_only_point_head(self):
        data = SensorPartitions(self.complete, self.complete, self.complete, dataset="FD001")
        run = experiment("RGCNU", partitions=data, device="cpu")
        model = run.model.model
        x, y = next(iter(run.loaders.training_batches))
        model.eval()
        point, dispersion = model(x, train=True)
        self.assertEqual(tuple(point.shape), (len(y), 1))
        self.assertEqual(tuple(dispersion.shape), tuple(point.shape))
        self.assertTrue(torch.equal(model(x), point))
        loss = run.model.loss(x, y)
        self.assertEqual(loss.item(), nn.functional.mse_loss(point, y).item())
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.fusion.fc1.parameters()))
        self.assertTrue(all(p.grad is None for p in model.fusion.fc2.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                            for p in model.tdl.parameters()))

    def test_cvae_mixed_population_and_independent_encoder_transfer(self):
        for group in (self.complete, self.censored):
            subset = SensorPartitions(group, self.complete, self.complete)
            with self.assertRaisesRegex(ValueError, "requires (labelled complete|unlabelled or truncated)"):
                experiment("cvae", partitions=subset, device="cpu")
        data = SensorPartitions(self.mixed, self.complete, self.complete)
        run = experiment("cvae", partitions=data, device="cpu",
                         overrides=dict(epochs=1, pretrain_epochs=1, batch_size=4))
        model = run.model
        x = next(iter(run.loaders.validation))[0]
        model.eval()
        for branch in ("u", "l"):
            explicit = model.reconstruct(x, sample=False, branch=branch)
            forwarded = model(x, reconstruct=True, sample=False, branch=branch)
            self.assertTrue(all(torch.equal(left, right) for left, right in zip(explicit, forwarded)))
        self.assertTrue(torch.equal(model(x, reconstruct=True, sample=False)[0],
                                    model.reconstruct(x, sample=False)[0]))
        labelled = dict(model.encoder_l.named_parameters())
        unlabelled = dict(model.encoder_u.named_parameters())
        original_labeled = {name: p.detach().clone() for name, p in labelled.items()}
        self.assertEqual(set(labelled), set(unlabelled))
        self.assertEqual(len(run.loaders.train[0].dataset), 5)
        self.assertEqual(len(run.loaders.train[1].dataset), 4)
        run.pretrain()
        self.assertTrue(all(torch.equal(p, original_labeled[name]) for name, p in labelled.items()))
        preparation, downstream = run._stages()
        self.assertEqual(len(preparation), 1)
        next(iter(downstream))  # Run the transfer at the downstream boundary.
        for name, parameter in labelled.items():
            self.assertNotEqual(parameter.data_ptr(), unlabelled[name].data_ptr())
            self.assertTrue(torch.equal(parameter, unlabelled[name]))

    def test_cvae_checkpoint_keeps_its_kl_reduction_and_forecast(self):
        data = SensorPartitions(self.mixed, self.complete, self.complete)
        with TemporaryDirectory() as directory:
            run = experiment("cvae", partitions=data, seed=17, device="cpu")
            path = Path(directory) / "model.pt"
            run.save_checkpoint(path)
            expected = run.predict()
            current = load_model(path, partitions=data, device="cpu")
            self.assertEqual(current.pretraining_loss.keywords["kl_dim"], -1)

            np.testing.assert_allclose(current.predict()["y_pred"], expected["y_pred"], rtol=1e-6, atol=1e-7)

    def test_convolutional_padding_preserves_odd_and_even_kernel_geometry(self):
        settings = dict(in_channels=2, seq_len=12, num_layers=4, base_filters=2,
                        latent_dim=3, dropout=0.)
        for kernel in (3, 4):
            encoder = Encoder(kernel_size=kernel, norm_outputs=False, **settings)
            decoder = Decoder(kernel_size=kernel, **settings)
            self.assertEqual(encoder.padding, (kernel - 1, 0))
            self.assertEqual(decoder.padding, encoder.padding)
            x = torch.randn(2, 2, 12, requires_grad=True)
            if kernel == 3:
                latent = encoder(x)
                self.assertEqual(tuple(latent.shape), (2, 3))
            else:
                # The legacy even-kernel flat geometry does not match its encoder.
                with self.assertRaises(RuntimeError):
                    encoder(x)
                latent = torch.randn(2, 3, requires_grad=True)
            reconstruction = decoder(latent)
            self.assertEqual(tuple(reconstruction.shape), (2, 2, 12 if kernel == 3 else 10))
            reconstruction.sum().backward()
            self.assertIsNotNone(decoder.layers[0].weight.grad)
            if kernel == 3:
                self.assertIsNotNone(x.grad)

    def test_distinct_validation_reductions_on_uneven_batches(self):
        model = nn.Sequential()
        loader = [(torch.ones(3), torch.zeros(3)), (torch.tensor([3.]), torch.zeros(1))]
        criterion = lambda p, y: (p - y).pow(2).mean().sqrt()
        objective = lambda model, batch: criterion(model(batch[0]), batch[1])
        self.assertEqual(batch_mean(loader, objective, "cpu")(model), 2.)
        self.assertEqual(batch_mean(loader, objective, "cpu", weighted=True)(model), 1.5)
        self.assertAlmostEqual(point_validation_score(model, loader, 1., "cpu", criterion=criterion),
                               np.sqrt(3.))


class ReaderAndAdapterTest(unittest.TestCase):
    def test_milling_window_endpoints_and_strides(self):
        from numpy.lib import stride_tricks

        run = np.arange(225 * 2).reshape(225, 2)
        labels = np.arange(225, 0, -1)

        def windows(array, window_shape, axis):
            view = stride_tricks.as_strided(
                array, shape=(len(array) - window_shape + 1, array.shape[1], window_shape),
                strides=(array.strides[0], array.strides[1], array.strides[0]))
            return view

        for reader_class, stride in ((MillingReader, 10), (CNCMillingReader, 100)):
            with self.subTest(reader=reader_class.__name__):
                reader = SimpleNamespace(
                    _preparator=SimpleNamespace(load_runs=lambda _: ([run], [labels])),
                    window_size=4, max_rul=150, norm_rul=True, first_time_to_predict=None)
                with patch.object(stride_tricks, "sliding_window_view", windows, create=True):
                    xs, ys = reader_class.load_complete_split(reader, "validation")
                starts = range(0, len(run) - 3, stride)
                np.testing.assert_array_equal(xs[0], np.stack([run[start:start+4] for start in starts]))
                np.testing.assert_array_equal(ys[0], np.minimum(labels[np.arange(3, len(run), stride)], 150) / 150)

    def test_custom_trainer_prediction_adapter_keeps_loader_contract(self):
        class CustomTrainer(BaseTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.prediction_adapter = self.adapter

            def adapter(self, model, loader, partitions):
                self.asserted_inputs = (model, loader, partitions)
                return {"y_true": np.array([1.]), "y_pred": np.array([2.])}

        x = np.zeros((3, 5, 2), dtype=np.float32)
        y = np.array([2., 1., 0.], dtype=np.float32)
        raw = ([x], [y])
        data = SensorPartitions(raw, raw, raw)
        run = experiment(partitions=data, trainer_class=CustomTrainer, device="cpu")
        loader = run.loaders.test
        run.predict(loader)
        self.assertIs(run.asserted_inputs[0], run.model)
        self.assertIs(run.asserted_inputs[1], loader)
        self.assertIsInstance(run.asserted_inputs[2], LoaderPartitions)
        self.assertEqual(run.evaluate(metrics=["rmse"])["sample_count"], 1)

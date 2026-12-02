"""Fit representative estimator compositions and verify public contracts."""

import unittest

import numpy as np
import torch

from rulforge import component_catalog, reconstruction_architectures
from rulforge.components import (
    AttentionDecoder, Flatten, GRUEncoder, LSTMEncoder, MLPHead, PooledConv, TemporalConvEncoder,
)
from rulforge.components._registry import build_encoder, require_output
from rulforge.data import SurvivalTarget
from rulforge.methods import AE, DirectRegression, Similarity, WeibullRUL


class ReleaseIntegrationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        rng = np.random.RandomState(7)
        self.windows = [rng.normal(size=(8, 12, 3)).astype(np.float32) for _ in range(2)]
        self.unlabelled = [rng.normal(size=(8, 12, 3)).astype(np.float32)]
        self.targets = [np.arange(8, 0, -1, dtype=np.float32) for _ in self.windows]
        self.options = dict(epochs=1, batch_size=4, learning_rate=.003, device="cpu")

    def fit_regression(self, method):
        method.fit(self.windows, self.targets)
        self.assertTrue(np.isfinite(method.predict(self.windows)["y_pred"]).all())

    def fit_survival(self, encoder, projector="original"):
        windows = [run[:1] for run in self.windows] * 2
        targets = [SurvivalTarget.from_endpoint(asset, 12, 30 + asset, int(asset != 1))
                   for asset in range(len(windows))]
        method = WeibullRUL(encoder=encoder, projector=projector, **self.options)
        method.fit(windows, targets, landmark=12)
        self.assertTrue(np.isfinite(method.predict(windows)["y_pred"]).all())

    def test_global_encoders_fit_independent_estimators(self):
        for encoder in (lambda: LSTMEncoder(3, hidden_dim=4), lambda: PooledConv(3, 4, kernel_size=3)):
            self.fit_regression(DirectRegression(backbone=encoder(), **self.options))
            self.fit_survival(encoder())

        def cnn():
            return TemporalConvEncoder(3, 4, 3, 4, 4, 12, 0., False)

        self.fit_regression(DirectRegression(backbone=cnn(), **self.options))
        ae = AE(architecture="cnn_autoencoder", encoder=cnn(), pretrain_epochs=1, **self.options)
        ae.fit(self.windows, self.targets, unlabelled=self.unlabelled)
        self.assertTrue(np.isfinite(ae.predict(self.windows)["y_pred"]).all())

    def test_global_readouts_fit_independent_estimators(self):
        self.fit_regression(DirectRegression(backbone=LSTMEncoder(3, hidden_dim=4),
                                             regressor=MLPHead(4), **self.options))
        self.fit_regression(AE(encoder=LSTMEncoder(3, hidden_dim=4), regressor=MLPHead(4),
                               decoder=AttentionDecoder(4, 12, 3, num_layers_lstm=1),
                               pretrain_epochs=1, **self.options))
        self.fit_regression(DirectRegression(backbone=LSTMEncoder(3, hidden_dim=4, readout="sequence"),
                                             projector=Flatten(output_size=48), **self.options))
        self.fit_survival(LSTMEncoder(3, hidden_dim=4, readout="sequence"), Flatten(output_size=48))

    def test_directional_readout_preserves_order_without_claiming_sam_semantics(self):
        original = GRUEncoder(3, 4, num_layers=2, bidirectional=True)
        windows = torch.from_numpy(self.windows[0])
        sequence, state = original(windows)
        probe = build_encoder({"name": "gru", "hyperparameters": {
            "hidden_dim": 4, "num_layers": 2, "bidirectional": True, "readout": "directions",
        }}, input_dim=3)
        probe.load_state_dict(original.state_dict())
        self.assertEqual(probe.output_kind, "gru_directional_sequence")
        for actual, expected in zip(probe(windows), sequence.split(4, dim=-1)):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(original.terminal(state), torch.cat((state[-2], state[-1]), dim=1)))
        with self.assertRaisesRegex(ValueError, "gru_directional_sequence.*bidirectional_sequence.*sam_bigru"):
            require_output(probe, "bidirectional_sequence")

    def test_stacked_lstm_preserves_default_and_per_layer_dropout(self):
        probe = build_encoder({"name": "stacked_lstm", "hyperparameters": {
            "hidden_sizes": [4, 6], "dropout": [0., 1.], "dropout_last": True, "readout": "sequence",
        }}, input_dim=3)
        windows = torch.from_numpy(self.windows[0])
        self.assertEqual(probe.output_kind, "sequence")
        encoded = probe(windows)
        self.assertEqual(tuple(encoded.shape), (8, 12, 6))
        self.assertTrue(torch.equal(encoded, torch.zeros_like(encoded)))
        original = build_encoder({"name": "stacked_lstm", "hyperparameters": {
            "hidden_sizes": [4, 6], "dropout": 0.,
        }}, input_dim=3)
        original.load_state_dict(probe.state_dict())
        self.assertTrue(torch.equal(original(windows), probe.eval()(windows)[:, -1]))

    def test_architecture_selection_requires_scientific_compatibility(self):
        self.assertEqual(set(reconstruction_architectures()), {"cnn_autoencoder", "lstm_autoencoder", "smsae"})
        self.assertEqual(Similarity(architecture="lstm_autoencoder").autoencoder.__name__, "LSTMAutoencoder")
        with self.assertRaisesRegex(ValueError, "SMSAE.*health_sequence.*vector.*cnn_autoencoder"):
            AE(architecture="smsae")
        with self.assertRaisesRegex(ValueError, "AutoencoderPretraining.*vector.*health-indicator.*lstm_autoencoder"):
            Similarity(architecture="cnn_autoencoder")
        self.assertNotEqual(component_catalog("encoders")["probabilistic_lstm"]["representation"],
                            component_catalog("encoders")["diffusion_lstm"]["representation"])

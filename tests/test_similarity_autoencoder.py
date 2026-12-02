"""Exercise autoencoder injection through the public similarity estimator."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from rulforge.methods import Similarity
from rulforge.components.similarity.autoencoders import LSTMAutoencoder, SMSAE


class SimilarityAutoencoderTest(unittest.TestCase):
    def test_lstm_fit_predict_and_checkpoint(self):
        rng = np.random.RandomState(7)
        windows = [rng.randn(n, 4, 3).astype(np.float32) for n in (6, 8)]
        labels = [np.arange(len(run) - 1, -1, -1, dtype=np.float32) for run in windows]
        options = dict(epochs=1, batch_size=2, device="cpu")
        factory = partial(LSTMAutoencoder, hidden_dim=5)
        estimator = Similarity(architecture=factory, **options).fit(windows, labels)
        self.assertIsInstance(estimator.network, LSTMAutoencoder)
        self.assertEqual(estimator.network.encoder.hidden_size, 5)
        forecast = estimator.predict([windows[0][:3]])
        self.assertEqual(np.asarray(forecast["y_pred"]).shape, (1,))
        self.assertEqual(forecast["representations"].shape, (1, 1))
        self.assertTrue(np.isfinite(forecast["representations"]).all())

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "similarity.pt"
            estimator.save_checkpoint(checkpoint)
            instance = LSTMAutoencoder(3, hidden_dim=5)
            restored = Similarity(architecture=instance, **options).fit(windows, labels)
            self.assertIs(restored.network, instance)
            restored.load_checkpoint(checkpoint)
            actual = restored.predict([windows[0][:3]])
            np.testing.assert_array_equal(actual["representations"], forecast["representations"])
            np.testing.assert_array_equal(actual["y_pred"], forecast["y_pred"])
            default = Similarity(**options).fit(windows, labels)
            self.assertIsInstance(default.network, SMSAE)
            with self.assertRaisesRegex(RuntimeError, "state_dict"):
                default.load_checkpoint(checkpoint)

    def test_masked_context(self):
        model = LSTMAutoencoder(input_dim=3, hidden_dim=4)
        x = torch.randn(2, 4, 3)
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.uint8)
        padding = mask == 0
        reconstruction, hi, signal, effective_mask = model(x, mask, return_context=True)
        self.assertEqual(reconstruction.shape, x.shape)
        self.assertEqual(hi.shape, (2, 4, 1))
        self.assertIs(signal, x)
        self.assertIs(effective_mask, mask)
        self.assertTrue(torch.equal(hi[padding], torch.zeros_like(hi[padding])))
        _, modified_hi = model(x.masked_fill(padding.unsqueeze(-1), 50.), mask)
        self.assertTrue(torch.equal(hi, modified_hi))

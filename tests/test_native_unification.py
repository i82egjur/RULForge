"""Controlled checks for model operations migrated to the native benchmark."""
import unittest

import numpy as np
import torch

from rulforge.components.representation_learning.metric_learning.least_squares import fit_latent_readout
from rulforge.methods.representation_learning.generative.rvae import RecurrentVAE
from rulforge.methods.direct_regression.probabilistic.rve import _rve_network


class NativeReadoutTest(unittest.TestCase):
    def test_least_squares_matches_archived_sklearn_readout(self):
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import minmax_scale

        rng = np.random.RandomState(5)
        train, test = rng.normal(size=(12, 4)).astype(np.float32), rng.normal(size=(5, 4)).astype(np.float32)
        targets = rng.normal(size=12)
        for rank in ("full", "one", "zero", "underdetermined"):
            with self.subTest(rank=rank):
                x, test_x = train.copy(), test.copy()
                if rank == "one":
                    x[:, 1:] = x[:, :1] * np.arange(2, 5)
                    test_x[:, 1:] = test_x[:, :1] * np.arange(2, 5)
                if rank == "zero":
                    x[:] = 1.
                if rank == "underdetermined":
                    x = x[:3]
                t = targets[:len(x)]
                weight, bias = fit_latent_readout(torch.from_numpy(x), torch.from_numpy(t))
                old = LinearRegression().fit(x, minmax_scale(t))
                expected = old.predict(test_x)
                actual = torch.from_numpy(test_x).mv(weight) + bias
                np.testing.assert_allclose(actual.numpy(), expected, atol=2e-5, rtol=2e-5)


class RVETest(unittest.TestCase):
    def test_initializer_and_prediction_contract(self):
        model = _rve_network(3, hidden_dim=5, latent_dim=2)
        self.assertIs(type(model), RecurrentVAE)
        self.assertIsNone(model.decoder)
        inputs = torch.zeros(4, 6, 3)
        self.assertEqual(model(inputs).shape, (4, 1))
        self.assertEqual(model(inputs, n_samples=50).shape, (50, 4, 1))
        for suffix in ("", "_reverse"):
            recurrent = getattr(model.lstm, "weight_hh_l0" + suffix)
            identity = recurrent.t().mm(recurrent).detach().numpy()
            np.testing.assert_allclose(identity, np.eye(5), atol=5e-7)
            bias = getattr(model.lstm, "bias_ih_l0" + suffix)
            np.testing.assert_array_equal(bias.detach().numpy(), np.repeat([0., 1., 0., 0.], 5))
            extra = getattr(model.lstm, "bias_hh_l0" + suffix)
            self.assertFalse(extra.requires_grad)
            self.assertEqual(extra.abs().sum().item(), 0.)

    def test_readout_compacts_masked_steps_and_uses_log_variance(self):
        model = _rve_network(3, hidden_dim=5, latent_dim=2).eval()
        x = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3) / 10
        masked = torch.cat((x[:, :1], x.new_full((1, 1, 3), -99.), x[:, 1:]), dim=1)
        noise = torch.ones(3, 1, 2)
        prediction, mean, logvar = model(masked, 3, True, noise)
        clean_mean, clean_logvar = model.encoder(x)
        self.assertTrue(torch.allclose(mean, clean_mean))
        self.assertTrue(torch.allclose(logvar, clean_logvar))
        expected = model.regressor(mean.unsqueeze(0) + noise * (0.5 * logvar).exp().unsqueeze(0))
        self.assertTrue(torch.equal(prediction, expected))
        with self.assertRaisesRegex(ValueError, "requires an RVAE decoder"):
            model.reconstruct(x)

class SharedObjectiveTest(unittest.TestCase):
    def test_gaussian_objectives_match_retired_expressions_and_gradients(self):
        import math
        from rulforge.components.generic.losses.crps import gaussian_crps
        from rulforge.components.generic.losses.nll import gaussian_nll

        mean = torch.tensor([0.3, -0.1, 0.8], requires_grad=True)
        std = torch.tensor([0.1, 0.5, 0.3], requires_grad=True)
        target = torch.tensor([0.2, 0.2, 1.0])
        residual = (target - mean) / std
        reference_nll = (std.log() + 0.5 * residual.pow(2) + 0.5 * math.log(2. * math.pi)).mean()
        reference_crps = (std * (residual * torch.erf(residual / math.sqrt(2.))
                                + math.sqrt(2. / math.pi) * (-0.5 * residual.pow(2)).exp()
                                - 1. / math.sqrt(math.pi))).mean()
        for actual, expected in ((gaussian_nll(mean, std, target), reference_nll),
                                 (gaussian_crps(mean, std, target).mean(), reference_crps)):
            self.assertAlmostEqual(actual.item(), expected.item(), places=6)
            actual_gradients = torch.autograd.grad(actual, (mean, std), retain_graph=True)
            expected_gradients = torch.autograd.grad(expected, (mean, std), retain_graph=True)
            for grad, reference in zip(actual_gradients, expected_gradients):
                np.testing.assert_allclose(grad.numpy(), reference.numpy(), atol=3e-7)


class EncoderCompositionTest(unittest.TestCase):
    def test_recurrent_rul_swaps_readout_components_and_validates_shapes(self):
        from rulforge.components.generic.projectors import (
            DenseProjection,
            LastState,
            LastStep,
            TemporalAverage,
        )
        from rulforge.components.generic.encoders.recurrent import LSTMEncoder
        from rulforge.components.generic.regressors.deterministic.mlp import MLPHead
        from rulforge.components.direct_regression.architectures.recurrent.lstm import LSTM

        encoder = LSTMEncoder(3, 4, 2, bidirectional=True, readout="state")
        regressor = MLPHead(2, squeeze=True)
        aggregator = LastState(bidirectional=True)
        projector = DenseProjection(8, 2)
        base = LSTM(3, encoder=encoder, projector=[aggregator, projector], regressor=regressor)
        pooled = LSTM(3, encoder=encoder, projector=[TemporalAverage(time_dim=1), projector], regressor=regressor)
        mapped = LSTM(3, encoder=encoder, projector=[aggregator, DenseProjection(8, 2, (5,))], regressor=regressor)
        x = torch.randn(2, 5, 3)
        sequence, (hidden, cell) = base.encode_features(x)
        self.assertEqual(cell.shape, (4, 2, 4))
        expected = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        self.assertTrue(torch.allclose(base(x), regressor(projector(expected)), atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(pooled(x), regressor(projector(sequence.mean(dim=1))), atol=1e-6, rtol=1e-5))
        self.assertEqual(mapped(x).shape, (2,))
        self.assertFalse(torch.allclose(aggregator((sequence, (hidden, cell))), LastStep()(sequence)))
        with self.assertRaisesRegex(ValueError, "bidirectionality"):
            LSTM(3, encoder=encoder, projector=LastState())
        with self.assertRaisesRegex(ValueError, "width"):
            LSTM(3, encoder=encoder, projector=[aggregator, torch.nn.Linear(4, 2)])
        with self.assertRaisesRegex(ValueError, "width"):
            LSTM(3, encoder=encoder, projector=[aggregator, projector],
                         regressor=MLPHead(3, squeeze=True))

    def test_sequence_projector_is_optional_and_does_not_collapse_time(self):
        from rulforge.components.generic.encoders.recurrent import LSTMEncoder
        from rulforge.components.generic.regressors.deterministic.gru import GRUReadout
        from rulforge.components.generic.encoded_regressor import EncodedRegressor

        encoder = LSTMEncoder(3, 4, 1, readout="sequence")
        x = torch.randn(2, 5, 3)
        model = EncodedRegressor(encoder, GRUReadout(4))
        self.assertTrue(torch.allclose(model.predict_with_representation(x)[1], encoder(x), atol=1e-6, rtol=1e-5))
        projection = torch.nn.Linear(4, 2)
        model = EncodedRegressor(encoder, GRUReadout(2), projector=projection)
        forecast, latent = model.predict_with_representation(x)
        self.assertEqual(forecast.shape, (2, 1))
        self.assertEqual(latent.shape, (2, 5, 2))
        self.assertTrue(torch.allclose(latent, projection(encoder(x)), atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(model.encode_features(x), encoder(x), atol=1e-6, rtol=1e-5))

    def test_masked_states_retain_alignment_and_lengths(self):
        from rulforge.components.direct_regression.masked_gaussian import MaskedVariationalLSTM

        encoder = MaskedVariationalLSTM(3, 5, 2).eval()
        x = torch.randn(3, 5, 3)
        x[0, 1] = x[0, 4] = x[1, :] = -99.
        encoded = encoder.encode_features(x)
        aligned = encoded.aligned_sequence()
        self.assertEqual(encoded.lengths.tolist(), [3, 0, 5])
        self.assertEqual(aligned.shape, (3, 5, 10))
        self.assertFalse((aligned[~encoded.mask] != 0).any().item())
        self.assertFalse((encoded.states[1][:, 1] != 0).any().item())
        clean = encoder.encode_features(x[0, encoded.mask[0]].unsqueeze(0))
        self.assertTrue(torch.allclose(aligned[0, encoded.mask[0]], clean.sequence[0], atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(encoder(x)[0][0], encoder.projector(encoder.aggregator(clean))[0][0], atol=1e-6, rtol=1e-5))

    def test_cvae_reconstructs_full_projected_sequence_and_predicts_from_features(self):
        from rulforge.components.generic.projectors.gaussian import GaussianProjection
        from rulforge.methods.representation_learning.generative.cvae import CVAERUL

        projector = GaussianProjection(7, 7, input_kind="sequence")
        model = CVAERUL(3, projector=projector).eval()
        x = torch.randn(2, 5, 3)
        self.assertIsNot(model.encoder_u.projector, model.encoder_l.projector)
        self.assertIs(model.encoder_l.projector.stages[0], projector)
        self.assertIs(model.encoder_u.projector.stages[0], projector)
        reconstruction, mean, logvar = model.reconstruct(x, sample=False, branch="l")
        self.assertEqual(reconstruction.shape, x.shape)
        self.assertEqual(mean.shape, (2, 5, 7))
        self.assertEqual(logvar.shape, mean.shape)
        self.assertTrue(torch.allclose(model(x), model.prediction_head(model.encoder_l.encode_features(x)), atol=1e-6, rtol=1e-5))
        model(x).sum().backward()
        self.assertIsNone(projector.location.weight.grad)
        reconstruction.sum().backward()
        self.assertIsNotNone(projector.location.weight.grad)

    def test_fit_accepts_constructor_components_and_registry_selections(self):
        from rulforge.components.generic.projectors.dense_layer import DenseProjection
        from rulforge.components.generic.encoders.recurrent import LSTMEncoder
        from rulforge.configs import load_config
        from rulforge.methods import DirectRegression

        config = load_config("lstm", overrides={"architectures": {
            "projector": ["last_step", {"name": "dense_projection", "hyperparameters": {"output_dim": 2}}],
        }})
        self.assertEqual(config["architectures"]["projector"][0], "last_step")
        encoder = LSTMEncoder(3, 4, 1, readout="state")
        projector = DenseProjection(4, 2)
        model = DirectRegression(backbone=encoder, projector=["last_step", projector],
                     epochs=1, batch_size=4, device="cpu")
        x = np.random.RandomState(10).normal(size=(8, 5, 3)).astype(np.float32)
        y = np.arange(8, 0, -1, dtype=np.float32)
        before = projector[0].weight.detach().clone()
        model.fit(x, y)
        self.assertIn("y_pred", model.predict(x))
        self.assertIs(model.network.encoder.backbone, encoder)
        self.assertFalse(torch.equal(before, projector[0].weight))

    def test_astgcnn_exposes_nodes_before_optional_readout_projection(self):
        from rulforge.components.generic.layers import DenseProjection, TemporalAverage
        from rulforge.components.direct_regression.architectures.graph.astgcnn import ASTGCNN

        model = ASTGCNN(4, 8, 8, 6, 2, tcn_kernel=3, projector=[TemporalAverage(time_dim=1), DenseProjection(6, 3)]).eval()
        x = torch.randn(2, 4, 8)
        nodes = model.encode_features(x)
        prediction, features = model.predict_with_representation(x)
        self.assertEqual(nodes.shape, (2, 4, 6))
        self.assertEqual(prediction.shape, (2, 1))
        self.assertTrue(torch.allclose(features, model.projector.stages[1](nodes.mean(dim=1)), atol=1e-6, rtol=1e-5))


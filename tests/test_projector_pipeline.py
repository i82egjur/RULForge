"""Focused acceptance checks for representation projector composition."""
import unittest

import torch
from torch import nn

from rulforge.components.direct_regression.masked_gaussian import MaskedVariationalLSTM
from rulforge.components.generic.encoders.recurrent import LSTMEncoder
from rulforge.components.generic.projectors import DenseProjection, ProjectorPipeline
from rulforge.configs import load_config
from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.direct_regression.architectures.recurrent.lstm import LSTM


class ProjectorPipelineTest(unittest.TestCase):
    def test_cvae_transfers_injected_instance_and_refits(self):
        import numpy as np
        from rulforge.components.generic.projectors import GaussianProjection
        from rulforge.methods import CVAE

        class SequenceEncoder(nn.Linear):
            input_size, output_size, output_kind = 3, 4, "sequence"

        rng = np.random.RandomState(3)
        x = rng.randn(6, 5, 3).astype("float32")
        y = np.arange(5, -1, -1, dtype="float32")
        encoder = SequenceEncoder(3, 4)
        projection = GaussianProjection(4, 3, input_kind="sequence")
        estimator = CVAE(encoder=encoder, projector=projection, pretrain_epochs=1,
                         epochs=1, batch_size=3, device="cpu")
        for _ in range(2):
            estimator.fit(x, y, unlabelled=x)
            network = estimator.network
            self.assertIs(network.encoder_u, network.encoder_l)
            self.assertIs(network.encoder_u.backbone, encoder)
            self.assertIs(network.encoder_u.projector.stages[0], projection)
            self.assertIsNotNone(projection.location.weight.grad)
            self.assertFalse(encoder.weight.requires_grad)
            self.assertEqual(estimator.predict(x)["y_pred"].shape, (len(x),))

    def test_cnn_autoencoder_decodes_raw_features_with_predictive_pooling(self):
        import numpy as np
        from rulforge.methods import AE

        class SequenceEncoder(nn.Linear):
            input_size, output_size, output_kind = 3, 4, "sequence"

        class SequenceDecoder(nn.Linear):
            input_kind, output_kind = "sequence", "sensor_sequence"

        x = np.random.RandomState(7).randn(8, 12, 3).astype("float32")
        y = np.arange(7, -1, -1, dtype="float32")
        encoder = SequenceEncoder(3, 4)
        decoder = SequenceDecoder(4, 3)
        estimator = AE(preset="cnn_autoencoder", encoder=encoder, projector=["attention", "dense"], decoder=decoder,
                                   epochs=1, pretrain_epochs=1, batch_size=4, device="cpu")
        estimator.fit(x, y)
        self.assertIs(estimator.network.reconstruction_decoder, decoder)
        self.assertTrue(any(parameter is decoder.weight for parameter in estimator.network.parameters()))
        self.assertIsNotNone(decoder.weight.grad)
        self.assertEqual(estimator.predict(x)["representations"].shape, (len(x), 4))

    def test_original_and_no_transform(self):
        x = torch.randn(3, 5, 3)
        base = LSTM(3, 4, 5, dropout=0).eval()
        explicit = LSTM(3, 4, 5, dropout=0, projector="original").eval()
        explicit.load_state_dict(base.state_dict(), strict=True)
        self.assertTrue(torch.equal(base(x), explicit(x)))
        self.assertTrue(torch.equal(base(x), base.regressor(base.encode_features(x)[:, -1, :])))

        encoder = LSTMEncoder(3, 4, 1, readout="state")

        class StateRegressor(nn.Module):
            def forward(self, encoded):
                return encoded[1][0][-1, :, 0]

        for selection in (None, []):
            model = LSTM(3, encoder=encoder, regressor=StateRegressor(), projector=selection)
            prediction, encoded = model.predict_with_representation(x)
            self.assertTrue(torch.equal(encoded[0], encoder(x)[0]))
            self.assertTrue(torch.equal(prediction, encoder(x)[1][0][-1, :, 0]))

    def test_independently_configured_stages_follow_list_order(self):
        selections = [
            {"name": "dense_projection", "hyperparameters": {"output_dim": 6, "hidden_dims": [7]}},
            {"name": "attention", "hyperparameters": {"attention_size": 3}},
        ]
        config = load_config("lstm", overrides={"architectures": {"projector": selections}})
        model = LSTM(3, 4, 5, dropout=0, selections=config["architectures"])
        x = torch.randn(2, 4, 3)
        dense, attention = model.encoder.projector.stages
        sequence = model.encode_features(x)
        self.assertEqual(dense[0].out_features, 7)
        self.assertEqual(attention.attention.out_features, 3)
        self.assertEqual(attention.input_size, 6)
        self.assertIsInstance(model.encoder.projector.stages, nn.Sequential)
        expected = attention(dense(sequence))
        self.assertTrue(torch.equal(model.predict_with_representation(x)[1], expected))
        self.assertTrue(torch.equal(model(x), model.regressor(expected)))
        self.assertIsNone(load_config("lstm", overrides={"architectures": {"projector": None}})
                          ["architectures"]["projector"])

    def test_external_instance_is_used_without_forward_probe(self):
        class Scale(nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = nn.Parameter(torch.full((1,), 2.))
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return x * self.gain

        scale = Scale()
        model = LSTM(3, 4, 5, dropout=0, regressor=nn.Linear(5, 1),
                             projector=["mean_pooling", scale])
        self.assertEqual(scale.calls, 0)
        self.assertIs(model.encoder.projector.stages[1], scale)
        self.assertTrue(any(parameter is scale.gain for parameter in model.parameters()))
        self.assertTrue(torch.equal(model.state_dict()["encoder.projector.stages.1.gain"], scale.gain))
        self.assertEqual(scale.gain.item(), 2.)
        model.double().eval()
        self.assertFalse(scale.training)
        self.assertEqual(scale.gain.dtype, torch.float64)
        model.train()
        self.assertTrue(scale.training)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        model(torch.randn(3, 5, 3, dtype=torch.float64)).sum().backward()
        self.assertIsNotNone(scale.gain.grad)
        optimizer.step()
        self.assertNotEqual(scale.gain.item(), 2.)

    def test_bayesrul_preserves_external_affine_parameters(self):
        from rulforge.components.direct_regression.variational.gaussian_rul import GaussianRUL

        class WindowEncoder(nn.Module):
            output_kind = "vector"
            output_size = 4

            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(15, self.output_size)

            def forward(self, windows):
                return self.linear(windows.reshape(windows.size(0), -1))

        encoder = WindowEncoder()
        for method in ("hnn", "fo"):
            affine = nn.Linear(4, 3)
            weight = affine.weight.detach().clone()
            model = GaussianRUL(
                (5, 3), encoder=encoder, method=method,
                posterior={"initial_scale": 0.05, "prior_loc": 0., "prior_scale": 1.,
                           "initialize_from_weights": True},
                projector=affine)
            self.assertIs(model.encoder.projector.stages[0], affine)
            self.assertTrue(torch.equal(affine.weight, weight))
            location, scale = model(torch.randn(2, 5, 3))
            self.assertEqual(location.shape, scale.shape)
            location.sum().backward()
            self.assertIsNotNone(affine.weight.grad)

    def test_seq2seq_decoder_receives_raw_states_even_when_projection_changes(self):
        from rulforge.components.direct_regression.architectures.recurrent.attention_lstm import AttentionLSTM

        class StateDecoder(nn.Module):
            def forward(self, decoder_input, sequence, state):
                self.received = (sequence, state)
                return state[0][-1, :, :1]

        encoder = LSTMEncoder(3, 4, 1, readout="state")
        decoder = StateDecoder()
        x = torch.randn(2, 5, 3)
        original = AttentionLSTM(encoder, decoder, 3)
        changed = AttentionLSTM(encoder, decoder, 3, projector=None)
        prediction, raw = changed.predict_with_representation(x)
        self.assertIs(raw[0], decoder.received[0])
        self.assertIs(raw[1], decoder.received[1])
        self.assertTrue(torch.equal(prediction, original(x)))

    def test_pipeline_reports_incompatible_stage_contracts(self):
        with self.assertRaisesRegex(ValueError, "Unknown.*missing.*attention.*last_state"):
            LSTM(3, projector="missing")
        with self.assertRaisesRegex(ValueError, "stage 2.*last_step.*'vector'.*width 5.*DenseProjection.*width 8"):
            LSTM(3, 4, 5, projector=["last_step", DenseProjection(8, 3)])
        with self.assertRaisesRegex(ValueError, "stage 2.*last_step.*'vector'.*attention.*sequence"):
            LSTM(3, 4, 5, projector=["last_step", "attention"])

        class Narrow(nn.Module):
            def forward(self, x):
                return x[..., :2]

        pipeline = ProjectorPipeline([Narrow(), "last_state"], input_kind="sequence", input_size=3)
        with self.assertRaisesRegex(ValueError, r"stage 2.*Narrow.*last_state.*lstm_state.*\(4, 5, 2\)"):
            pipeline(torch.randn(4, 5, 3))

        pipeline = ProjectorPipeline([Narrow(), DenseProjection(3, 1)], input_kind="vector", input_size=3)
        with self.assertRaisesRegex(ValueError, r"stage 2.*Narrow.*width 2.*DenseProjection.*width 3.*\(4, 2\)"):
            pipeline(torch.randn(4, 3))

    def test_masked_recurrent_and_probabilistic_representations(self):
        encoder = MaskedVariationalLSTM(3, 4, 2)
        x = torch.randn(3, 5, 3)
        x[0, 1] = x[0, -1] = x[1, :] = -99.
        model = EncodedRegressor(encoder, nn.Sequential(),
                                 projector=["identity", "last_state", encoder.projector])
        pipeline = model[0].projector
        self.assertIsInstance(pipeline.stages, nn.ModuleList)
        self.assertIs(pipeline.stages[2], encoder.projector)
        self.assertTrue(pipeline.stages[1].bidirectional)
        raw = model.encode_features(x)
        self.assertIs(pipeline.stages[0](raw), raw)
        self.assertEqual(raw.lengths.tolist(), [3, 0, 5])
        self.assertEqual(pipeline.output_kind, "logvar_vector")
        for actual, expected in zip(model(x), encoder(x)):
            self.assertTrue(torch.equal(actual, expected))

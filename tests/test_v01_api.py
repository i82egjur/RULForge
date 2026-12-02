"""Exercise the public v0.1 constructors and their scientific profiles."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rulforge import complete_architectures, methods
from rulforge.components import AttentionDecoder, LSTMEncoder, MLPHead
from rulforge.components.direct_regression.architectures.recurrent import LSTM
from rulforge.methods.direct_regression.deterministic.direct_regression import _ARCHITECTURES


class PointNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 1)

    def forward(self, windows):
        return self.head(windows.mean(dim=1))


class GaussianNetwork(PointNetwork):
    def forward(self, windows):
        loc = super().forward(windows)
        return loc, torch.ones_like(loc)


class V01APITest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(41)
        self.x = [rng.normal(size=(n, 12, 3)).astype(np.float32) for n in (8, 10)]
        self.y = [np.arange(n - 1, -1, -1, dtype=np.float32) for n in (8, 10)]
        self.options = dict(device="cpu", epochs=1, batch_size=4)

    def test_complete_architecture_presets_and_conflicts(self):
        catalogue = complete_architectures()
        self.assertEqual({row["preset"] for row in catalogue.values()}, set(_ARCHITECTURES))
        self.assertTrue(all(key == key.lower() for key in catalogue))
        self.assertEqual(Counter(row["family"] for row in catalogue.values()),
                         dict(convolutional=3, recurrent=3, transformer=1, graph=12))
        self.assertEqual(len({row["documentation"] for row in catalogue.values()}), len(catalogue))
        for key, row in catalogue.items():
            with self.subTest(key=key):
                self.assertEqual(methods.DirectRegression(architecture=key)._preset, row["preset"])
                self.assertEqual(methods.DirectRegression(architecture=row["preset"])._preset, row["preset"])
                self.assertEqual(methods.DirectRegression(architecture=row["name"])._preset, row["preset"])
        for key, penalty in (("LOGO", "graph_smoothness"), ("HAGCN", "kl_div")):
            self.assertEqual(methods.DirectRegression(architecture=key)._config["losses"]["regularization"]["name"], penalty)
        with self.assertRaisesRegex(ValueError, "either architecture or encoder"):
            methods.DirectRegression(architecture=PointNetwork(), encoder="lstm")

    def test_object_and_named_direct_regression(self):
        network = PointNetwork()
        weights = network.head.weight.detach().clone()
        result = methods.DirectRegression(architecture=network, **self.options).fit(self.x, self.y)
        self.assertIs(result.network, network)
        self.assertFalse(torch.equal(weights, network.head.weight.detach()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "point.pt"
            expected = result.predict(self.x)["y_pred"]
            result.save_checkpoint(path)
            restored = methods.DirectRegression(architecture=PointNetwork(), **self.options).load_checkpoint(path)
            np.testing.assert_array_equal(expected, restored.predict(self.x)["y_pred"])
        named = methods.DirectRegression(architecture="lstm", **self.options).fit(self.x, self.y)
        self.assertIsInstance(named.network, LSTM)
        model = LSTM(input_size=3)
        complete = methods.DirectRegression(architecture=model, **self.options).fit(self.x, self.y)
        self.assertIs(complete.network, model)
        self.assertEqual(complete.predict(self.x)["y_pred"].shape, (18,))

    def test_component_objects_and_ae(self):
        encoder = LSTMEncoder(3, hidden_dim=5)
        regressor = MLPHead(5, (4,))
        model = methods.DirectRegression(encoder=encoder, regressor=regressor, **self.options).fit(self.x, self.y)
        self.assertIs(model.network.encoder, encoder)
        self.assertIs(model.network.regressor, regressor)
        decoder = AttentionDecoder(5, 12, 3, num_layers_lstm=1)
        autoencoder = methods.AE(encoder=encoder, projector="last_state", decoder=decoder, regressor="mlp",
                                 reconstruction_loss=nn.L1Loss(), regression_loss="mse",
                                 fine_tuning="frozen", pretrain_epochs=1, **self.options).fit(self.x, self.y)
        self.assertIs(autoencoder._trainer.pretraining_components, decoder)
        self.assertFalse(any(parameter.requires_grad for parameter in encoder.parameters()))
        self.assertEqual(autoencoder.predict(self.x)["y_pred"].shape, (18,))

    def test_injected_optimization_and_fine_tuning(self):
        from rulforge.components.generic.training.standard import Standard
        from rulforge.components.representation_learning.fine_tuning import Frozen, Joint

        configured = []

        def optimizer(parameters):
            optimizer = torch.optim.SGD(parameters, lr=.01)
            configured.append(optimizer)
            return optimizer

        point = methods.DirectRegression(architecture=PointNetwork(), optimization=Standard(optimizer, clip=.5),
                                         **self.options).fit(self.x, self.y)
        self.assertEqual(len(configured), 1)
        self.assertIs(configured[0].param_groups[0]["params"][0], point.network.head.weight)

        for policy, trainable in ((Frozen(), False), (Joint(), True)):
            with self.subTest(policy=type(policy).__name__):
                model = methods.CVAE(fine_tuning=policy, pretrain_epochs=1, **self.options)
                model.fit(self.x, self.y, unlabelled=self.x)
                self.assertEqual({p.requires_grad for p in model.network.encoder_l.parameters()}, {trainable})
                self.assertTrue(all(not p.requires_grad for p in model.network.decoder.parameters()))

    def test_bayesian_defaults_and_flipout_contract(self):
        snapshots = Path(__file__).resolve().parent / "fixtures/bayesian-configs"
        for estimator in (methods.HeteroscedasticRegression(), methods.MCDropoutRegression(),
                          methods.DeepEnsembleRegression(), methods.LocalReparameterizationRegression(),
                          methods.FlipoutRegression(), methods.FlipoutRegression(encoder="lstm"),
                          methods.RadialVariationalRegression()):
            with self.subTest(preset=estimator._preset):
                path = snapshots / (estimator._preset + ".json")
                expected = json.loads(path.read_text())
                # Physical settings belong to a measured signal.
                expected["feature_extractor"].update(sampling_rate=None, band=None)
                self.assertEqual(estimator._config, expected)
        recurrent = methods.FlipoutRegression(encoder="lstm", draws=2, **self.options).fit(self.x, self.y)
        self.assertEqual(recurrent.predict(self.x)["distribution"]["loc"].shape, (2, 18))
        with self.assertRaisesRegex(ValueError, "Flipout"):
            methods.FlipoutRegression(encoder=LSTMEncoder(3), **self.options).fit(self.x, self.y)

    def test_ensemble_factory_and_checkpoint(self):
        constructed = []

        def member():
            constructed.append(torch.initial_seed())
            return GaussianNetwork()

        estimator = methods.DeepEnsembleRegression(member_factory=member, ensemble_size=2, seed=17, **self.options)
        estimator.fit(self.x, self.y)
        self.assertEqual(constructed, [17, 18])
        self.assertEqual(estimator.network.seeds, (17, 18))
        self.assertIsNot(estimator.network.members[0].head.weight, estimator.network.members[1].head.weight)
        prediction = estimator.predict(self.x)["distribution"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ensemble.pt"
            estimator.save_checkpoint(path)
            restored = methods.DeepEnsembleRegression(member_factory=member, ensemble_size=2, **self.options)
            restored.load_checkpoint(path)
            self.assertEqual(restored.network.seeds, (17, 18))
            np.testing.assert_allclose(restored.predict(self.x)["distribution"]["loc"], prediction["loc"], rtol=1e-6)
        shared = GaussianNetwork()
        with self.assertRaisesRegex(ValueError, "independent"):
            methods.DeepEnsembleRegression(member_factory=lambda: shared, ensemble_size=2,
                                           **self.options).fit(self.x, self.y)

    def test_similarity_restores_reference_trajectories(self):
        factory = dict(architecture="lstm_autoencoder", **self.options)
        estimator = methods.Similarity(**factory).fit(self.x, self.y)
        probe = [self.x[0][:5]]
        expected = estimator.predict(probe)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "similarity.pt"
            estimator.save_checkpoint(path)
            restored = methods.Similarity(**factory).load_checkpoint(path)
            np.testing.assert_allclose(expected["y_pred"], restored.predict(probe)["y_pred"])
            other = methods.Similarity(**factory).fit([x[:4] for x in self.x], [y[:4] for y in self.y])
            other.load_checkpoint(path)
            np.testing.assert_allclose(expected["y_pred"], other.predict(probe)["y_pred"])

    def test_survival_heads_and_right_censored_targets(self):
        from rulforge.data import SurvivalTarget

        x = [run[:1] for run in self.x] * 2
        targets = [SurvivalTarget.from_endpoint(i, 12, t, event)
                   for i, (t, event) in enumerate(((30, 1), (25, 0), (22, 1), (40, 1)))]
        options = dict(lr=.003, window_size=12, **self.options)
        for cls, width, extra in (
                (methods.CoxPH, 1, {}),
                (methods.DeepHit, 4, {"bins": 4, "likelihood_weight": .5, "sigma": .1}),
                (methods.DiscreteWeibullRUL, 2, {}),
                (methods.WeibullRUL, 2, {})):
            with self.subTest(method=cls.__name__):
                head = nn.Linear(8, width)
                fitted = cls(head=head, encoder=LSTMEncoder(3, hidden_dim=8),
                             **dict(options, **extra)).fit(x, targets, landmark=12)
                self.assertIs(fitted.network[1], head)
                result = fitted.predict(x)
                self.assertEqual(result["y_pred"].shape, (4,))
                survival = result["distribution"].survival([0., 1., 5.])
                self.assertTrue((np.diff(survival, axis=1) <= 1e-12).all())

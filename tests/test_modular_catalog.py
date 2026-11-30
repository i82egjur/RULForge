"""Public component workflow checks on small, disjoint sensor partitions."""
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import rulforge
from benchmarks.datasets.configuration import load_config
from tools._benchmark import available_architectures, available_methods, experiment, load_model
from rulforge.data import SensorPartitions


def sensor_data():
    """Return labelled splits with an independent unlabelled training pool."""
    rng = np.random.RandomState(17)
    windows = [rng.normal(size=(8, 6, 3)).astype(np.float32) for _ in range(4)]
    target = [np.arange(8, 0, -1, dtype=np.float32)]
    return SensorPartitions(([windows[0]], target), ([windows[1]], target),
                            ([windows[2]], target), pretraining=[windows[3]])


def predictor_options(regressor="mlp"):
    """Return the point predictor specification shared by workflows A–C."""
    return {
        "epochs": 1,
        "batch_size": 4,
        "architectures": {
            "encoder": {"name": "stacked_lstm", "hyperparameters": {"hidden_sizes": [5, 4], "dropout": 0.0}},
            "regressor": regressor,
        },
        "training": {"protocol": "supervised"},
        "losses": {"supervised": "mse"},
        "evaluation": {"metrics": ["rmse"]},
    }


def weights(module):
    return tuple(parameter.detach().clone() for parameter in module.parameters())


class ModularWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.data = sensor_data()

    def assertChanged(self, before, module):
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, module.parameters())))

    def assertUnchanged(self, before, module):
        self.assertTrue(all(torch.equal(old, new) for old, new in zip(before, module.parameters())))

    def assertPointReport(self, run):
        prediction = run.predict()
        self.assertEqual(prediction["y_pred"].shape, (8,))
        report = run.evaluate(prediction=prediction)
        self.assertEqual(report["sample_count"], 8)
        self.assertEqual(report["metrics"]["deterministic"]["rmse"]["status"], "ok")

    def test_a_supervised_encoder_and_mlp_update(self):
        options = predictor_options({"name": "mlp", "hyperparameters": {"hidden_dims": [6]}})
        run = experiment("modular", partitions=replace(self.data, pretraining=None), overrides=options, device="cpu")
        self.assertIsNone(run.pretraining_components)
        self.assertNotIn("decoder", run.hyperparameters["architectures"])
        encoder, head = weights(run.encoder), weights(run.regressor)
        x, _ = next(iter(run.loaders.train))
        self.assertEqual(tuple(run.model(x).shape), (4, 1))
        run.fit()
        self.assertChanged(encoder, run.encoder)
        self.assertChanged(head, run.regressor)
        self.assertTrue(any(parameter.grad is not None for parameter in run.encoder.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in run.regressor.parameters()))
        self.assertPointReport(run)

    def test_b_reconstruction_transfers_exact_encoder_and_freezes_downstream(self):
        options = predictor_options({"name": "mlp", "hyperparameters": {"hidden_dims": [6]}})
        options["training"] = {"protocol": "window_reconstruction", "fine_tuning": "frozen"}
        options["architectures"]["decoder"] = {
            "name": "recurrent", "hyperparameters": {"num_layers_lstm": 1, "num_hidden_lstm": 5},
        }
        options["losses"]["pretraining"] = "mse"
        options["pretrain_epochs"] = 1
        run = experiment("modular", partitions=self.data, overrides=options, device="cpu")
        decoder = run.pretraining_components
        before, decoder_before, head_before = weights(run.encoder), weights(decoder), weights(run.regressor)
        self.assertTrue(torch.is_tensor(next(iter(run.loaders.pretraining))))
        run.pretrain()
        self.assertChanged(before, run.encoder)
        self.assertChanged(decoder_before, decoder)
        self.assertUnchanged(head_before, run.regressor)
        self.assertIs(run.encoder, run.model.encoder)
        pretrained, decoded = weights(run.encoder), weights(decoder)

        def forbid_decoder(*ignored):
            self.fail("The decoder executed outside pretraining")

        handle = decoder.register_forward_pre_hook(forbid_decoder)
        try:
            run.fine_tune()
            self.assertUnchanged(pretrained, run.encoder)
            self.assertUnchanged(decoded, decoder)
            self.assertTrue(all(not parameter.requires_grad for parameter in run.encoder.parameters()))
            self.assertChanged(head_before, run.regressor)
            self.assertPointReport(run)
        finally:
            handle.remove()

        self.assertFalse(any("decoder" in name for name in run.model.state_dict()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "modular.pt"
            run.save_checkpoint(path)
            restored = load_model(path, device="cpu", partitions=self.data)
            self.assertUnchanged(pretrained, restored.encoder)
            self.assertUnchanged(decoded, restored.pretraining_components)
            self.assertEqual(restored.history, run.history)
            self.assertPointReport(restored)
            restored.pretrain()
            self.assertChanged(pretrained, restored.encoder)

    def test_c_replace_mlp_with_linear_or_gaussian_head(self):
        for head in ("linear", "positive_gaussian"):
            with self.subTest(head=head):
                options = predictor_options(head)
                if head == "positive_gaussian":
                    options["losses"]["supervised"] = "gaussian_nll"
                    options["evaluation"]["metrics"].append("nll")
                run = experiment("modular", partitions=replace(self.data, pretraining=None), overrides=options, device="cpu")
                self.assertEqual(type(run.encoder).__name__, "StackedLSTM")
                before = weights(run.regressor)
                run.fit()
                self.assertChanged(before, run.regressor)
                if head == "linear":
                    self.assertPointReport(run)
                else:
                    forecast = run.predict()
                    self.assertEqual(forecast["distribution"]["mean"].shape, (8,))
                    self.assertTrue((forecast["distribution"]["std"] > 0).all())
                    self.assertEqual(run.evaluate(prediction=forecast)["metrics"]["probabilistic"]["nll"]["status"], "ok")

    def test_d_reject_incompatible_head_decoder_and_loss(self):
        options = predictor_options()
        options["architectures"]["encoder"] = "convolutional"
        with self.assertRaisesRegex(ValueError, "convolutional.*window layout adapter"):
            load_config("modular", overrides=options)
        options = predictor_options("gru")
        with self.assertRaisesRegex(ValueError, "Regression stage.*stacked_lstm.*vector.*gru.*sequence"):
            load_config("modular", overrides=options)
        options = predictor_options()
        options["training"]["protocol"] = "window_reconstruction"
        options["architectures"]["decoder"] = "seq2seq_lstm"
        with self.assertRaisesRegex(ValueError, "Reconstruction stage.*stacked_lstm.*vector.*seq2seq_lstm.*lstm_state"):
            load_config("modular", overrides=options)
        options = predictor_options()
        options["losses"]["supervised"] = "gaussian_nll"
        with self.assertRaisesRegex(ValueError, "Regression stage.*mlp.*point_column.*gaussian_nll.*gaussian.*point"):
            load_config("modular", overrides=options)

    def test_joint_fine_tuning_with_canonical_lstm_and_vector_mlp(self):
        options = predictor_options({"name": "mlp_vector", "hyperparameters": {"hidden_dims": [6]}})
        options["architectures"].update(
            encoder={"name": "lstm", "hyperparameters": {"hidden_dim": 4, "num_layers": 1}},
            decoder={"name": "recurrent", "hyperparameters": {"num_layers_lstm": 1, "num_hidden_lstm": 5}},
        )
        options["training"] = {"protocol": "window_reconstruction", "fine_tuning": "joint"}
        options["losses"]["pretraining"] = "mse"
        options["pretrain_epochs"] = 1
        run = experiment("modular", partitions=self.data, overrides=options, device="cpu")
        run.pretrain()
        encoder, decoder = weights(run.encoder), weights(run.pretraining_components)
        head = weights(run.regressor)
        run.fine_tune()
        self.assertChanged(encoder, run.encoder)
        self.assertChanged(head, run.regressor)
        self.assertUnchanged(decoder, run.pretraining_components)
        x, _ = next(iter(run.loaders.train))
        prediction, representation = run.model.predict_with_representation(x)
        self.assertEqual(tuple(prediction.shape), (4,))
        self.assertEqual(tuple(representation.shape), (4, 4))
        self.assertPointReport(run)


class PublicCatalogTest(unittest.TestCase):
    def test_discovery_uses_executable_registries(self):
        from importlib import import_module
        from rulforge.losses import build_loss

        catalog = rulforge.component_catalog()
        self.assertEqual(set(catalog), {"encoders", "projectors", "decoders", "regressors", "training_protocols",
                                        "pretraining_losses", "regression_losses", "evaluation_metrics"})
        for category, discovery in (("encoders", available_architectures("encoder")),
                                    ("projectors", available_architectures("projector")),
                                    ("decoders", available_architectures("decoder")),
                                    ("regressors", available_architectures("regressor")),
                                    ("pretraining_losses", rulforge.available_pretraining_losses()),
                                    ("regression_losses", rulforge.available_regression_losses()),
                                    ("evaluation_metrics", rulforge.available_metrics()),
                                    ("training_protocols", rulforge.available_training_protocols())):
            self.assertEqual(set(catalog[category]), set(discovery))
            self.assertEqual(catalog[category], rulforge.component_catalog(category))
        for category in ("encoders", "projectors", "decoders", "regressors"):
            for entry in catalog[category].values():
                module, symbol = entry["implementation"].rsplit(".", 1)
                self.assertTrue(callable(getattr(import_module(module), symbol)))
        objectives = set(catalog["pretraining_losses"]) | set(catalog["regression_losses"])
        self.assertEqual(objectives, set(rulforge.available_losses()))
        for name in objectives:
            options = {"temporal_displacement_crps": {"latent_dim": 4}}.get(name, {})
            self.assertTrue(callable(build_loss(name, **options)))
        self.assertEqual(catalog["pretraining_losses"]["mse"], catalog["regression_losses"]["mse"])
        self.assertEqual(set(rulforge.available_training_protocols(modular_only=True)),
                         {"supervised", "window_reconstruction"})
        self.assertTrue(set(available_methods()).isdisjoint(catalog["training_protocols"]))
        self.assertIs(rulforge.Evaluator.available_metrics, rulforge.available_metrics)

    def test_families_and_variants_resolve(self):
        models = rulforge.model_catalog()
        self.assertEqual(set(models), set(rulforge.available_models()))
        self.assertEqual(models["gcu-transformer"]["name"], "GCU-Transformer")
        self.assertEqual(models["lstm-attention"]["name"], "LSTM encoder-decoder with attention")
        self.assertEqual(models["stacked-lstm-mlp"]["name"], "Stacked LSTM with MLP regressor")
        self.assertEqual(models["cnn-regression"]["variants"]["default"]["encoder"], "convolutional")
        self.assertEqual(tuple(models["rvae"]["variants"]), ("joint-reconstruction",))
        self.assertEqual(tuple(models["cvae"]["variants"]), ("feature-gru-frozen",))
        self.assertEqual(len(models["bayesrul"]["variants"]), 6)
        configurations = set()
        protocols = set(rulforge.available_training_protocols())
        for family, model in models.items():
            for variant, entry in model["variants"].items():
                with self.subTest(family=family, variant=variant):
                    old = entry["historical_identifier"]
                    configurations.add(old)
                    self.assertIn(entry["protocol"], protocols)
                    self.assertEqual(entry["default_config"], load_config(old))
                    expected = load_config(old, "FD001")
                    self.assertEqual(expected, load_config(family, "FD001", variant=variant))
                    self.assertEqual(expected, load_config(entry["selector"], "FD001"))
        self.assertEqual(configurations, set(available_methods()))
        self.assertNotIn("cvae_corrected", available_methods())
        self.assertNotIn("rvae_nahuel", available_methods())
        self.assertEqual(rulforge.model_catalog("rve")["name"], "RVE")
        with self.assertRaisesRegex(ValueError, "Unknown variant.*rvae"):
            load_config("rvae", variant="missing")


    def test_configuration_precedence_and_saved_json(self):
        family = "ASTGCNN"
        default = load_config(family)
        dataset = load_config(family, "CMAPSS-FD001")
        self.assertNotEqual(default["architecture"], dataset["architecture"])
        updated = load_config(family, "FD001", {"lr": 0.007, "epochs": 2})
        self.assertEqual(updated["graph_training"]["num_epochs"], 2)
        custom = load_config("modular", overrides=predictor_options())

        with tempfile.TemporaryDirectory() as tmp:
            for name, config in ((family, updated), ("modular", custom)):
                path = Path(tmp) / (name + ".json")
                path.write_text(json.dumps(config))
                dataset = "FD001" if name == family else None
                self.assertEqual(config, load_config(name, dataset, path))

    def test_injected_components_use_same_modular_training(self):
        from torch import nn

        class MeanEncoder(nn.Module):
            output_kind = "vector"
            output_size = 2

            def __init__(self):
                super().__init__()
                self.project = nn.Linear(3, 2)

            def forward(self, x):
                return self.project(x.mean(dim=1))

        head = nn.Linear(2, 1)
        head.input_kind, head.prediction_kind = "vector", "point_column"
        encoder = MeanEncoder()
        run = experiment("modular", device="cpu", partitions=replace(sensor_data(), pretraining=None), encoder=encoder, regressor=head,
                                  overrides=predictor_options(), loss=nn.L1Loss())
        run.fit()
        self.assertIs(run.model.encoder, encoder)
        self.assertIs(run.model.regressor, head)
        self.assertEqual(run.evaluate()["metrics"]["deterministic"]["rmse"]["status"], "ok")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "injected.pt"
            run.save_checkpoint(path)
            replacement = nn.Linear(2, 1)
            replacement.input_kind, replacement.prediction_kind = "vector", "point_column"
            restored = load_model(path, device="cpu", partitions=sensor_data(),
                                           encoder=MeanEncoder(), regressor=replacement, loss=nn.L1Loss())
            np.testing.assert_array_equal(run.predict()["y_pred"], restored.predict()["y_pred"])

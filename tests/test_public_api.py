"""Enforce the versioned public namespaces, registries and selector contracts."""

from importlib import import_module
from inspect import signature
import json
from pathlib import Path
import sys
import unittest

import torch

from rulforge import complete_architectures, method_catalog
from rulforge.components.encoders import LSTMEncoder
from rulforge.components.networks import LSTMAutoencoder
from rulforge.methods import AE, DirectRegression, Similarity
from scripts.generate_public_api import MANIFEST, resolve, snapshot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _documentation_examples import discover, import_rows


class PublicAPITest(unittest.TestCase):
    def test_manifest_matches_live_api_and_has_one_canonical_path(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(snapshot(), manifest)
        objects = set()
        for row in manifest["symbols"]:
            path, _, name = row["canonical_import"].rpartition(".")
            with self.subTest(path=path, name=name):
                self.assertLessEqual(len(path.split(".")), 3)
                module = import_module(path)
                self.assertIn(name, module.__all__)
                obj = getattr(module, name)
                self.assertNotIn(id(obj), objects)
                objects.add(id(obj))
                for alias in row["aliases"]:
                    self.assertIs(obj, resolve(alias))
        self.assertNotIn("torchquantum", sys.modules)

    def test_architecture_registry_and_predict_contract(self):
        catalog = method_catalog()
        self.assertEqual(len(catalog), 26)
        for name in catalog:
            estimator = getattr(import_module("rulforge.methods"), name)
            with self.subTest(estimator=name):
                self.assertEqual(str(signature(estimator.predict)), "(self, X, *, terminal=False)")
                for callable_name in ("fit", "evaluate"):
                    self.assertEqual(list(signature(getattr(estimator, callable_name)).parameters)[:3],
                                     ["self", "X", "y"])
        for key, row in complete_architectures().items():
            with self.subTest(architecture=key):
                self.assertEqual(DirectRegression(architecture=key)._preset, row["preset"])
                self.assertIsInstance(resolve(row["implementation"]), type)
        for role, keys in snapshot()["registry"].items():
            if role in {"method_configurations", "architecture_aliases", "component_aliases", "training_protocols"}:
                continue
            for key, path in keys.items():
                with self.subTest(role=role, key=key):
                    self.assertTrue(callable(resolve(path)))

    def test_deprecated_selectors_use_the_same_contract(self):
        with self.assertWarnsRegex(DeprecationWarning, "model=.*architecture="):
            point = DirectRegression(model="lstm")
        self.assertEqual(point._config, DirectRegression("lstm")._config)
        encoder = LSTMEncoder(3)
        with self.assertWarnsRegex(DeprecationWarning, "backbone=.*encoder="):
            composed = DirectRegression(backbone=encoder)
        self.assertIs(composed._components["encoder"], encoder)
        with self.assertWarnsRegex(DeprecationWarning, "preset=.*architecture="):
            reconstruction = AE(architecture="cnn_autoencoder", preset="cnn_autoencoder")
        self.assertEqual(reconstruction._config, AE(architecture="cnn_autoencoder")._config)
        for selection in ("lstm", LSTMAutoencoder, LSTMAutoencoder(input_dim=3)):
            with self.subTest(selection=selection):
                with self.assertWarnsRegex(DeprecationWarning, "autoencoder=.*architecture="):
                    legacy = Similarity(autoencoder=selection)
                self.assertIs(legacy.autoencoder, Similarity(architecture=selection).autoencoder)

    def test_conflicting_selectors(self):
        for estimator, arguments, error in (
            (DirectRegression, dict(architecture="cnn", model="lstm"), "architecture.*model"),
            (DirectRegression, dict(encoder="lstm", backbone="gru"), "encoder.*backbone"),
            (DirectRegression, dict(architecture="lstm", encoder="lstm"), "architecture.*encoder"),
            (AE, dict(architecture="cnn_autoencoder", preset="smsae"), "architecture.*preset"),
            (Similarity, dict(architecture="smsae", autoencoder="lstm"), "architecture.*autoencoder"),
            (Similarity, dict(architecture="lstm_autoencoder", encoder="lstm"), "architecture.*components"),
        ):
            with self.subTest(estimator=estimator.__name__, error=error), self.assertRaisesRegex(ValueError, error):
                estimator(**arguments)

    def test_canonical_examples_and_discovery(self):
        examples = list(discover(ROOT / "rulforge"))
        populated = {example.category for example in examples if example.code or example.argument}
        self.assertTrue({"rst", "included source", "readme", "notebook", "python script",
                         "docstring doctest", "development", "synthetic fixture"} <= populated)
        self.assertTrue(any(example.policy == "SKIPPED_EXTERNAL_DATA" for example in examples))
        self.assertEqual([row for row in import_rows(examples) if row[4] == "FAIL"], [])

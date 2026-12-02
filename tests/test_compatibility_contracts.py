"""Exercise reusable objectives and validate the compatibility evidence inventory."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from rulforge.components.losses import MAELoss, SquaredErrorLoss
from rulforge.methods import AE, DirectRegression
from rulforge import method_catalog
from scripts._compatibility import compatibility_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_model_catalog import component_classifications, inventory, sections


class CompatibilityContractsTest(unittest.TestCase):
    def test_pointwise_loss_reuse_and_gradient(self):
        x = np.random.RandomState(7).normal(size=(8, 6, 3)).astype(np.float32)
        y = np.arange(8, 0, -1, dtype=np.float32)
        options = dict(epochs=1, batch_size=4, device="cpu")
        for key, objective, expected, gradient in (
            ("mae", MAELoss, 2.0, [.5, .5]),
            ("mse", SquaredErrorLoss, 5.0, [1., 3.]),
        ):
            with self.subTest(objective=key):
                predictions = torch.tensor([1., 3.], requires_grad=True)
                loss = objective()(predictions, torch.zeros_like(predictions))
                self.assertAlmostEqual(loss.item(), expected)
                loss.backward()
                np.testing.assert_array_equal(predictions.grad.numpy(), gradient)
                models = (
                    DirectRegression(configuration={"losses": {"supervised": key}}, **options),
                    AE(regression_loss=objective(), pretrain_epochs=1, **options),
                )
                for model in models:
                    model.fit(x, y)
                    values = model.predict(x)["y_pred"]
                    self.assertEqual(values.shape, y.shape)
                    self.assertTrue(np.isfinite(values).all())

    def test_matrix_has_evidence_and_covers_all_public_component_pairs(self):
        groups, options, _ = inventory()
        targets = {obj: (page, name, module) for page, name, module, obj in sections(groups)}
        roles = {obj: role for role, group in component_classifications(targets, options).items()
                 for objects in group.values() for obj in objects}
        catalog = method_catalog()
        rows = compatibility_rows(targets, options, roles, catalog, include_untested=True)
        for component in {row["component"] for row in rows}:
            self.assertEqual({row["estimator"] for row in rows if row["component"] == component}, set(catalog))
        self.assertTrue(all(row["evidence"] and row["output_contract"] for row in rows))
        self.assertTrue(all(row["compatibility_status"] in {"VERIFIED", "CONDITIONAL", "INCOMPATIBLE", "NOT_TESTED"}
                            for row in rows))
        for component, status, scope in (
            ("MAELoss", "VERIFIED", "global"),
            ("Standard", "VERIFIED", "global"),
            ("WeightPosterior", "CONDITIONAL", "subfamily"),
            ("DeepEnsemble", "VERIFIED", "subfamily"),
        ):
            self.assertTrue(any(row["component"] == component and row["compatibility_status"] == status
                                and row["reuse_scope"] == scope for row in rows))

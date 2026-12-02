"""Verify the installed public namespaces and fit a CPU regression model."""

from importlib import import_module
from inspect import signature
import json
from pathlib import Path

import numpy as np
import rulforge


def main():
    checkout = Path(__file__).resolve().parents[1]
    assert checkout not in Path(rulforge.__file__).resolve().parents
    manifest = json.loads((checkout / "public_api.json").read_text(encoding="utf-8"))
    for entry in manifest["symbols"]:
        path, _, name = entry["canonical_import"].rpartition(".")
        module = import_module(path)
        assert len(path.split(".")) <= 3
        assert name in module.__all__
        symbol = getattr(module, name)
        for alias in entry["aliases"]:
            alias_module, _, alias_name = alias.rpartition(".")
            assert symbol is getattr(import_module(alias_module), alias_name)

    from rulforge.methods import DirectRegression

    for name in rulforge.available_methods():
        estimator = getattr(rulforge.methods, name)
        assert str(signature(estimator.predict)) == "(self, X, *, terminal=False)"
    rng = np.random.RandomState(7)
    X = rng.normal(size=(12, 8, 3)).astype(np.float32)
    y = np.arange(12, 0, -1, dtype=np.float32)
    model = DirectRegression(architecture="lstm", epochs=1, batch_size=4, device="cpu").fit(X, y)
    assert model.predict(X)["y_pred"].shape == (len(y),)
    report = model.evaluate(X, y, metrics=["rmse"])
    assert report["metrics"]["deterministic"]["rmse"]["status"] == "ok"


if __name__ == "__main__":
    main()

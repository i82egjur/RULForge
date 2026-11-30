# RULForge

Fit remaining useful life (RUL) models on your own sensor windows or asset
trajectories. Each predefined method has a Python class with `fit()` and
`predict()`.

```python
from rulforge.models import LSTM, RVE

point_model = LSTM(hidden_dim=64, num_layers=2, dropout=0.1)
point_model.fit(X_train, y_train, validation_data=(X_val, y_val))
remaining_life = point_model.predict(X_test)["y_pred"]

probabilistic_model = RVE(hidden_dim=64, latent_dim=2, draws=30)
probabilistic_model.fit(X_train, y_train)
draws = probabilistic_model.predict(X_test)["distribution"]["samples"]
```

Pass an array shaped `(windows, time, channels)` or a list of those arrays,
one per asset. Targets align with window endpoints. The
[sensor input guide](docs/data.rst) covers raw trajectories, unlabelled runs,
and censoring.

- [Getting started](docs/getting-started.rst)
- [Model catalog](MODEL_CATALOG.md)
- [Code structure](CODE_STRUCTURE.md)
- [Documentation](docs/index.rst)

Regenerate the catalogues from the current package before building the Sphinx
site. Generate the sources in the library environment and build HTML in an
environment that provides the pinned documentation dependencies.

```bash
python scripts/generate_model_catalog.py
python -m sphinx -n -W -b html docs docs/_build/scientific-html
```

## Installation

With NumPy, SciPy, PyTorch and scikit-learn available in your environment,
install the package from the repository root.

```bash
python -m pip install --no-deps --no-build-isolation .
```

The validation environment is `k40` with Python 3.7.12 and PyTorch 1.0.1.
Dataset adapters and presets for reproducing benchmark runs are under
[`benchmarks/datasets`](benchmarks/datasets). They have their own dependencies.

# RULForge v0.1

Estimate remaining useful life (RUL) from ordered sensor windows or asset trajectories.

```python
from rulforge.methods import DirectRegression, RVE

point = DirectRegression(model="lstm")
point.fit(X_train, y_train, validation_data=(X_val, y_val))
remaining_life = point.predict(X_test)["y_pred"]

latent = RVE(hidden_dim=64, latent_dim=2, draws=30)
latent.fit(X_train, y_train)
draws = latent.predict(X_test)["distribution"]["samples"]
```

Each window array has shape `(windows, time, channels)`. Pass a list of arrays to preserve
asset boundaries. Targets align with window endpoints and predictions use the original RUL units.

Import estimator classes from `rulforge.methods` and reusable neural modules from
`rulforge.components`. `DirectRegression(model="lstm")` selects a complete network
and its scientific configuration. Complete networks live under
`rulforge.components.direct_regression.architectures` in the convolutional,
recurrent, Transformer and graph families. Use `rulforge.complete_architectures()`
to inspect their families and import paths. Use `rulforge.method_catalog()` for
resolved scientific configurations.

```python
from rulforge.components.direct_regression.architectures.recurrent import LSTM
from rulforge.methods import DirectRegression

point = DirectRegression(model=LSTM(input_size=3))
```

Use `DirectRegression(backbone=..., regressor=...)` to compose reusable named or
initialized components.

Training and prediction run through internal batch execution in
`rulforge.core.training` and `rulforge.core.inference`. To configure optimization
or transfer learning, pass a compatible strategy directly to the method.

```python
import torch
from functools import partial

from rulforge.components.generic.training.standard import Standard
from rulforge.components.representation_learning.fine_tuning import Joint
from rulforge.methods import CVAE, DirectRegression

point = DirectRegression(optimization=Standard(partial(torch.optim.Adam, lr=1e-3), clip=1.0))
transfer = CVAE(fine_tuning=Joint())
```

MC Dropout, Deep Ensembles and heteroscedastic regression are probabilistic
methodologies. For example, `MCDropoutRegression(draws=30)` averages conditional
predictions over dropout masks. Ensemble methods aggregate predictions from
independent members.

- [Models](docs/models/index.rst) contains the trainable methods, their compatible architectures and components, and evaluation guidance.
- [Components](docs/components/index.rst) contains reusable encoders, projectors, regressors, decoders, layers, objectives and policies.
- [Model catalogue](MODEL_CATALOG.md) links to the canonical estimator pages.
- [Package structure](CODE_STRUCTURE.md) describes the source modules.

With NumPy, SciPy, PyTorch and scikit-learn available, install the package and its JSON presets.

```bash
python -m pip install --no-deps --no-build-isolation .
python -m rulforge list methods
python -m rulforge list architectures
python -m rulforge list components
```

Dataset readers and experiment runners live in `benchmarks/` and `tools/`.

Regenerate the catalogue and build HTML in a Sphinx environment.

```bash
python scripts/generate_model_catalog.py
python -m sphinx -b html docs docs/_build/scientific-html
```

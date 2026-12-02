# RULForge 0.1.0

RULForge estimates remaining useful life (RUL) from ordered sensor windows
and asset trajectories. It includes point and probabilistic regression,
pseudo-labelling, representation learning, survival analysis, and trajectory
similarity. The [documentation](https://i82egjur.github.io/RULForge/) describes
the methods, their assumptions, and compatible components.

## Install from a local checkout

Install from the checkout in an isolated Python environment. For CPU use,
select a CPU PyTorch build for your platform before installing RULForge.
See the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m pip install .
python -m rulforge list methods
```

## First prediction

```python
import numpy as np
from rulforge.methods import DirectRegression

rng = np.random.RandomState(7)
X_train = rng.normal(size=(12, 8, 3)).astype(np.float32)
y_train = np.arange(12, 0, -1, dtype=np.float32)
X_test = rng.normal(size=(6, 8, 3)).astype(np.float32)

model = DirectRegression(architecture="lstm", epochs=1, batch_size=4, device="cpu")
model.fit(X_train, y_train)
predictions = model.predict(X_test)["y_pred"]
print(predictions.shape)
```

Inputs have shape `(N, T, C)` for windows, time steps, and channels. Targets
align with window endpoints and use the same time units as the outputs. Keep
each asset's windows together when preparing independent splits. To use
validation-dependent selection, pass a held-out `validation_data=(X_val, y_val)`.
Use `model.evaluate(X_test, y_test)` when observed RUL is available.

Run the [C-MAPSS FD001 tutorial](docs/getting-started/fd001.rst) for a real-data
example. Start with `rulforge.methods` for estimators, `rulforge.components`
for reusable modules, and `rulforge.losses` for registered objectives.

## Citation and release status

Software citation metadata is in [CITATION.cff](CITATION.cff).
See [the changelog](CHANGELOG.md) for the release scope. Public redistribution
is pending project license approval and third-party provenance review.

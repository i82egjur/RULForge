Getting Started
===============

The example trains on a batch of sensor windows. Each window has eight
time steps and three channels, with one observed RUL at its endpoint.

.. code-block:: python

   import numpy as np
   from rulforge.models import LSTM

   rng = np.random.default_rng(0)
   X_train = rng.normal(size=(24, 8, 3)).astype("float32")
   y_train = np.arange(23, -1, -1, dtype="float32")
   X_test = rng.normal(size=(4, 8, 3)).astype("float32")

   model = LSTM(hidden_dim=64, num_layers=2, dropout=0.1, epochs=1, device="cpu")
   model.fit(X_train, y_train)
   predictions = model.predict(X_test)
   print(predictions["y_pred"])

For predictive draws, fit an RVE to the same inputs.

.. code-block:: python

   from rulforge.models import RVE

   model = RVE(hidden_dim=32, latent_dim=2, draws=30, epochs=1, device="cpu")
   model.fit(X_train, y_train)
   samples = model.predict(X_test)["distribution"]["samples"]

See :doc:`data` for raw trajectories, independent validation data, and
label-free training streams.

See :doc:`architectures/composition` to choose the encoder, projector
and RUL head independently.

Installation
------------

Use an environment with NumPy, SciPy, PyTorch and scikit-learn. From the
repository root, install the package with the dependencies already present.

.. code-block:: console

   python -m pip install --no-deps --no-build-isolation .

The validation environment is Python 3.7.12 and PyTorch 1.0.1. Dataset
adapters and benchmark presets are available in the repository under
``benchmarks/datasets``.

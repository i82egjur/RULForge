Overview
--------

Uses stacked recurrent layers to encode degradation trends within an observation window. An MLP maps the final time step to one point estimate per window.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/stacked-lstm-mlp.svg
   :alt: Sensor window. Stacked LSTMs → Last time step → MLP RUL head
   :class: model-architecture

Default components include :doc:`encoder (stacked_lstm) </components/encoders/recurrent/StackedLSTM>`, :doc:`regressor (recurrent_mlp) </components/regressors/deterministic/MLPHead>`.

Mathematical formulation
------------------------

Fit uses MSE on RUL normalized by a scale determined from training data, with RMSE for validation. The original readout selects :math:`h_T` from the final recurrent sequence. A sequence of explicit widths cannot be combined with ``num_layers``.

The supervised point term uses target and prediction in the model's objective units. For batch size :math:`B`, target :math:`y_i` and prediction :math:`\hat y_i`,

.. math::

   L=\frac{1}{B}\sum_{i=1}^B(\hat y_i-y_i)^2.

Training strategy
-----------------

Encoder and scalar point or Gaussian readout, or a preset predictor. Configured RUL objective and validation criterion. Predictor or selected downstream parameters. Single stage.

Examples
--------

.. code-block:: python

   import numpy as np
   from rulforge.methods import DirectRegression

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = DirectRegression(architecture='lstm', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

A model-specific publication has not been established. See `Journal article <https://doi.org/10.1162/neco.1997.9.8.1735>`__.
